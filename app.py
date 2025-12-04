import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
import pickle
import os

# Page configuration
st.set_page_config(
    page_title="Card Recommendation Tool",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for dark blue theme
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #0a1929 0%, #1a2332 100%);
        color: #e0e0e0;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0a1929 0%, #1a2332 100%);
    }
    
    h1 {
        color: #64b5f6;
        text-shadow: 0 0 10px rgba(100, 181, 246, 0.5);
        text-align: center;
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    
    h2 {
        color: #90caf9;
        text-align: center;
        font-size: 1.5rem;
        margin-bottom: 2rem;
        font-weight: 300;
    }
    
    h3 {
        color: #64b5f6;
        text-shadow: 0 0 8px rgba(100, 181, 246, 0.4);
        margin-top: 2rem;
        margin-bottom: 1.5rem;
    }
    
    .category-box {
        background: rgba(26, 35, 50, 0.8);
        border: 2px solid #64b5f6;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(100, 181, 246, 0.2);
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #1976d2 0%, #1565c0 100%);
        color: white;
        border: 2px solid #64b5f6;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-size: 1.2rem;
        font-weight: bold;
        width: 100%;
        box-shadow: 0 4px 15px rgba(100, 181, 246, 0.3);
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #1565c0 0%, #0d47a1 100%);
        box-shadow: 0 6px 20px rgba(100, 181, 246, 0.5);
        transform: translateY(-2px);
    }
    
    .result-card {
        background: rgba(26, 35, 50, 0.9);
        border: 2px solid #64b5f6;
        border-radius: 15px;
        padding: 2rem;
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(100, 181, 246, 0.3);
    }
    
    .metric-container {
        background: rgba(15, 23, 42, 0.6);
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    label {
        color: #90caf9 !important;
        font-size: 1.1rem;
        font-weight: 500;
    }
    
    .stNumberInput>div>div>input {
        background: rgba(15, 23, 42, 0.8);
        color: #e0e0e0;
        border: 2px solid #64b5f6;
        border-radius: 8px;
    }
    
    .website-link {
        color: #90caf9 !important;
        text-decoration: none;
        border: 2px solid #64b5f6;
        padding: 0.5rem 1.5rem;
        border-radius: 8px;
        display: inline-block;
        background: rgba(100, 181, 246, 0.1);
        transition: all 0.3s ease;
        margin-top: 0.5rem;
    }
    
    .website-link:hover {
        background: rgba(100, 181, 246, 0.2);
        box-shadow: 0 4px 15px rgba(100, 181, 246, 0.4);
        transform: translateY(-2px);
    }
    
    </style>
""", unsafe_allow_html=True)

# Load data and model
@st.cache_data
def load_data():
    """Load credit cards data"""
    try:
        df_cards = pd.read_csv("creditcards.csv")
        return df_cards
    except Exception as e:
        st.error(f"Error loading creditcards.csv: {e}")
        return None

@st.cache_data
def load_cfpb_features():
    """Load CFPB features (pre-processed)"""
    try:
        if os.path.exists("cfpb_features.csv"):
            cfpb_features = pd.read_csv("cfpb_features.csv")
            return cfpb_features.set_index('card_name')
        return None
    except Exception as e:
        return None

@st.cache_resource
def load_model():
    """Load trained model if exists, otherwise return None"""
    if os.path.exists("trained_model.pkl") and os.path.exists("scaler.pkl"):
        try:
            with open("trained_model.pkl", "rb") as f:
                model = pickle.load(f)
            with open("scaler.pkl", "rb") as f:
                scaler = pickle.load(f)
            return model, scaler
        except Exception as e:
            st.warning(f"Could not load model: {e}")
            return None, None
    return None, None

def calculate_card_rewards(row, spending):
    """Calculate rewards for a card given spending"""
    total_rewards = 0
    
    spend_categories = {
        "Travel": spending['Travel'],
        "Dining": spending['Dining'],
        "Groceries": spending['Groceries'],
        "Online_Shopping": spending['Online'],
        "Other": spending['Other'],
    }
    
    choice_category = row["choice_category"]
    base_rate = row["base_rate"]
    grocery_rate = row["grocery_rate"]
    choice_rate = row["choice_rate"]
    quarterly_cap = row["quarterly_cap"]
    post_cap_rate = row["post_cap_rate"]
    
    for category_name, spend_amount in spend_categories.items():
        effective_rate = base_rate
        if category_name == choice_category:
            effective_rate = choice_rate
        elif category_name == "Groceries":
            effective_rate = grocery_rate
        
        monthly_cap_amount = float('inf')
        rate_after_cap = effective_rate
        
        if category_name == choice_category and quarterly_cap > 0:
            monthly_cap_amount = quarterly_cap / 3.0
            rate_after_cap = post_cap_rate
        
        rewards_up_to_cap = min(spend_amount, monthly_cap_amount) * effective_rate
        rewards_over_cap = max(0, spend_amount - monthly_cap_amount) * rate_after_cap
        total_rewards += rewards_up_to_cap + rewards_over_cap
    
    return total_rewards

def get_recommendations(spending, credit_score, df_cards, cfpb_features=None):
    """Get card recommendations based on spending and credit score"""
    # Calculate rewards for all cards
    results = []
    
    for idx, card in df_cards.iterrows():
        monthly_rewards = calculate_card_rewards(card, spending)
        annual_rewards = monthly_rewards * 12
        
        # Get annual fee and website from CFPB if available
        annual_fee = 0
        website = ''
        if cfpb_features is not None:
            card_name = card['card_name']
            if card_name in cfpb_features.index:
                try:
                    annual_fee = float(cfpb_features.loc[card_name, 'Annual_Fee'])
                    if pd.isna(annual_fee):
                        annual_fee = 0
                except:
                    annual_fee = 0
                
                try:
                    website_val = cfpb_features.loc[card_name, 'Website']
                    # Handle NaN, None, or empty strings
                    if pd.isna(website_val) or website_val == 'nan' or website_val == '' or str(website_val).strip() == '':
                        website = ''
                    else:
                        website = str(website_val).strip()
                        # Ensure URL is valid
                        if not website.startswith(('http://', 'https://')):
                            website = f'https://{website}' if website else ''
                except:
                    website = ''
        
        net_value = annual_rewards - annual_fee
        
        results.append({
            'card_name': card['card_name'],
            'choice_category': card.get('choice_category', 'N/A'),
            'monthly_rewards': monthly_rewards,
            'annual_rewards': annual_rewards,
            'annual_fee': annual_fee,
            'net_annual_value': net_value,
            'website': website
        })
    
    # Sort by net annual value
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('net_annual_value', ascending=False)
    
    return results_df

def main():
    # Title
    st.markdown("<h1>Card Recommendation Tool</h1>", unsafe_allow_html=True)
    st.markdown("<h2>Enter your monthly spending habits to find the optimal card</h2>", unsafe_allow_html=True)
    
    # Load data
    df_cards = load_data()
    if df_cards is None:
        st.error("Unable to load credit cards data. Please check creditcards.csv exists.")
        return
    
    cfpb_features = load_cfpb_features()
    
    # Sidebar for credit score
    with st.sidebar:
        st.markdown("### 💳 Additional Information")
        credit_score = st.slider(
            "Credit Score",
            min_value=600,
            max_value=850,
            value=720,
            step=10,
            help="Your credit score affects which cards you qualify for"
        )
    
    # Main content area
    st.markdown("<h3>Monthly Spending Categories</h3>", unsafe_allow_html=True)
    
    # Create two columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        travel_spend = st.number_input(
            "Travel",
            min_value=0.0,
            value=200.0,
            step=10.0,
            format="%.2f",
            key="travel",
            help="Monthly travel spending"
        )
        
        dining_spend = st.number_input(
            "Dining",
            min_value=0.0,
            value=300.0,
            step=10.0,
            format="%.2f",
            key="dining",
            help="Monthly dining/restaurant spending"
        )
        
        groceries_spend = st.number_input(
            "Groceries",
            min_value=0.0,
            value=400.0,
            step=10.0,
            format="%.2f",
            key="groceries",
            help="Monthly grocery spending"
        )
    
    with col2:
        online_spend = st.number_input(
            "Online Shopping",
            min_value=0.0,
            value=250.0,
            step=10.0,
            format="%.2f",
            key="online",
            help="Monthly online shopping spending"
        )
        
        other_spend = st.number_input(
            "Other",
            min_value=0.0,
            value=350.0,
            step=10.0,
            format="%.2f",
            key="other",
            help="Monthly other spending"
        )
    
    # Spending summary
    total_monthly = travel_spend + dining_spend + groceries_spend + online_spend + other_spend
    st.markdown(f"""
    <div style="background: rgba(26, 35, 50, 0.8); border: 2px solid #64b5f6; border-radius: 15px; padding: 1rem; margin: 1rem 0; text-align: center;">
        <h4 style="color: #90caf9; margin: 0;">Total Monthly Spending: <span style="color: #64b5f6;">${total_monthly:,.2f}</span></h4>
        <p style="color: #b0bec5; margin: 0.5rem 0 0 0;">Annual: ${total_monthly * 12:,.2f}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Get recommendations button
    if st.button("Get Card Recommendation", type="primary", use_container_width=True):
        if total_monthly == 0:
            st.warning("⚠️ Please enter your spending amounts to get recommendations.")
        else:
            with st.spinner("Analyzing your spending and finding the best cards..."):
                spending = {
                    'Travel': travel_spend,
                    'Dining': dining_spend,
                    'Groceries': groceries_spend,
                    'Online': online_spend,
                    'Other': other_spend
                }
                
                recommendations = get_recommendations(spending, credit_score, df_cards, cfpb_features)
                
                # Display top 3 recommendations
                st.markdown("<h3>✨ Your Top Card Recommendations</h3>", unsafe_allow_html=True)
                
                for idx in range(min(3, len(recommendations))):
                    card = recommendations.iloc[idx]
                    
                    # Determine if best choice
                    is_best = idx == 0
                    border_color = "#4caf50" if is_best else "#64b5f6"
                    badge = "⭐ BEST CHOICE" if is_best else f"#{idx+1}"
                    
                    card_display_name = card['card_name'].replace('_', ' ')
                    website = card.get('website', '')
                    
                    # Create card header with clickable link if website exists
                    # Check if website is valid and not empty/NaN
                    has_website = (website and 
                                 website != '' and 
                                 website != 'nan' and 
                                 str(website).strip() != '' and
                                 website.startswith(('http://', 'https://')))
                    
                    if has_website:
                        card_header = f"""
                        <div class="result-card" style="border-color: {border_color};">
                            <h4 style="color: #64b5f6; margin-top: 0;">
                                {badge} {card_display_name}
                            </h4>
                            <p style="margin-top: 0.5rem;">
                                <a href="{website}" target="_blank" class="website-link">
                                    🌐 Visit Card Website →
                                </a>
                            </p>
                        </div>
                        """
                    else:
                        card_header = f"""
                        <div class="result-card" style="border-color: {border_color};">
                            <h4 style="color: #64b5f6; margin-top: 0;">
                                {badge} {card_display_name}
                            </h4>
                        </div>
                        """
                    
                    st.markdown(card_header, unsafe_allow_html=True)
                    
                    # Create columns for metrics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric(
                            "Annual Rewards",
                            f"${card['annual_rewards']:,.2f}"
                        )
                    
                    with col2:
                        st.metric(
                            "Annual Fee",
                            f"${card['annual_fee']:,.2f}"
                        )
                    
                    with col3:
                        st.metric(
                            "Net Annual Value",
                            f"${card['net_annual_value']:,.2f}",
                            delta=f"${card['net_annual_value'] - recommendations.iloc[0]['net_annual_value']:,.2f}" if idx > 0 else None
                        )
                    
                    with col4:
                        st.metric(
                            "Optimizes",
                            card['choice_category'].replace('_', ' ') if pd.notna(card['choice_category']) else "All"
                        )
                    
                    st.markdown("---")
                
                # Show spending breakdown insight
                st.markdown("<h3> Spending Analysis</h3>", unsafe_allow_html=True)
                
                spending_breakdown = {
                    'Travel': travel_spend * 12,
                    'Dining': dining_spend * 12,
                    'Groceries': groceries_spend * 12,
                    'Online Shopping': online_spend * 12,
                    'Other': other_spend * 12
                }
                
                total_annual = sum(spending_breakdown.values())
                top_category = max(spending_breakdown.items(), key=lambda x: x[1])
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Annual Spending by Category:**")
                    for category, amount in sorted(spending_breakdown.items(), key=lambda x: x[1], reverse=True):
                        pct = (amount / total_annual) * 100
                        st.markdown(f"• **{category}**: ${amount:,.2f} ({pct:.1f}%)")
                
                with col2:
                    st.markdown("**💡 Optimization Tips:**")
                    if top_category[1] > total_annual * 0.30:
                        st.info(f"Your top spending is **{top_category[0]}** (${top_category[1]:,.2f}/year). Focus on cards that maximize rewards in this category!")
                    
                    if credit_score >= 750:
                        st.success(f" Excellent credit score ({credit_score})! You qualify for premium cards.")
                    elif credit_score >= 700:
                        st.info(f"Good credit score ({credit_score}). You qualify for most cards.")
                    else:
                        st.warning(f"Consider building your credit score to access better reward cards.")
                
                # Action items
                best_card = recommendations.iloc[0]
                st.markdown("<h3> Next Steps</h3>", unsafe_allow_html=True)
                st.markdown(f"""
                <div class="result-card">
                    <ol style="color: #e0e0e0; line-height: 2;">
                        <li>Use <strong>{best_card['card_name'].replace('_', ' ')}</strong> for all purchases to earn <strong>${best_card['net_annual_value']:,.2f}/year</strong></li>
                        <li>Always pay your balance in full to avoid interest fees</li>
                        <li>Review your card choice quarterly as spending patterns change</li>
                        <li>Consider signup bonuses when opening new cards</li>
                    </ol>
                </div>
                """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

