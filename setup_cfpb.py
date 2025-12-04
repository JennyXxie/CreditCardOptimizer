"""
Setup script to prepare CFPB data mapping for the Streamlit app
Run this once to create cfpb_features.csv with card mappings
"""
import pandas as pd

# Load CFPB data
print("Loading CFPB data...")
cfpb = pd.read_csv("cfpb2024.csv", header=0, low_memory=False, encoding='utf-8-sig')

# CFPB card mapping
cfpb_card_map = {
    "Blue Cash Preferred® Card": "Amex_Blue_Cash_Preferred",
    "Blue Cash Everyday® Card": "Amex_Blue_Cash_Everyday",
    "American Express® Gold Card": "Amex_Gold",
    "American Express® Green Card": "Amex_Green",
    "The Platinum Card®": "Amex_Platinum",
    "Bank of America Customized Cash Rewards": "BoA_Customized_Cash",
    "Bank of America Unlimited Cash Rewards": "BoA_Unlimited_Cash",
    "Bank of America Travel Rewards": "BoA_Travel_Rewards",
    "Bank of America Premium Rewards": "BoA_Premium_Rewards",
    "SavorOne Rewards": "Capital1_Savor_Rewards",
    "Savor Rewards": "Capital1_Savor_Rewards",
    "QuicksilverOne Rewards": "QuickSilverOne_Rewards",
    "Quicksilver": "QuickSilverOne_Rewards",
    "VentureOne Rewards": "VentureOne_Rewards",
    "Venture Rewards": "Venture_Rewards",
    "Amazon Prime Rewards Visa Card": "Chase_Amazon_Prime_Visa",
    "Amazon Rewards Visa Card": "Chase_Amazon_Prime_Visa",
    "Freedom Flex": "Chase_Freedom_Flex",
    "Freedom Unlimited": "Chase_Freedom_Unlimited",
    "Sapphire Preferred": "Chase_Sapphire_Preferred",
    "Sapphire Reserve": "Chase_Sapphire_Reserve",
    "Citi Double Cash": "Citi_Double_Cash",
    "Citi Custom Cash Card": "Citi_Custom_Cash",
    "Costco Anywhere Visa Card by Citi": "Citi_Costco_Visa",
    "Citi AAdvantage Platinum Select World Elite Mastercard": "Citi_AAdvantage_Platinum",
    "Citi Rewards Plus": "Citi_Rewards_Plus",
    "Citi Strata Premier": "Citi_Strata_Premier",
}

# Map CFPB product names to our card names
# First try direct mapping
cfpb['card_name'] = cfpb['Product Name'].map(cfpb_card_map)

# For cards that didn't match (due to special characters like non-breaking spaces),
# create a normalized mapping that handles whitespace variations
def normalize_for_mapping(text):
    """Normalize text for matching - handle special spaces and characters"""
    if pd.isna(text):
        return ''
    text_str = str(text)
    # Replace non-breaking spaces and other whitespace variants with regular space
    text_str = text_str.replace('\xa0', ' ').replace('\u00A0', ' ')
    # Normalize multiple spaces
    text_str = ' '.join(text_str.split())
    return text_str.strip()

# Create normalized mapping dictionary
normalized_cfpb_map = {normalize_for_mapping(k): v for k, v in cfpb_card_map.items()}

# Fill in missing mappings using normalized matching
missing_mask = cfpb['card_name'].isna()
for idx in cfpb[missing_mask].index:
    product_name = cfpb.loc[idx, 'Product Name']
    normalized_name = normalize_for_mapping(product_name)
    if normalized_name in normalized_cfpb_map:
        cfpb.loc[idx, 'card_name'] = normalized_cfpb_map[normalized_name]

cfpb_features = cfpb[['card_name', 'Annual Fee', 'Late Fee ($)', 'Targeted Credit Tiers', 'Website for Consumer']].dropna(subset=['card_name'])

# Extract annual fee as numeric
cfpb_features['Annual_Fee'] = pd.to_numeric(
    cfpb_features['Annual Fee'].astype(str).replace(r'[\$,]', '', regex=True), 
    errors='coerce'
).fillna(0)

# Extract late fee as numeric
cfpb_features['Late_Fee'] = pd.to_numeric(
    cfpb_features['Late Fee ($)'].astype(str).replace(r'[\$,]', '', regex=True), 
    errors='coerce'
).fillna(30)

# Credit tier
cfpb_features['Credit_Tier_Required'] = cfpb_features['Targeted Credit Tiers'].fillna('No credit score')

# Extract website for consumer
cfpb_features['Website'] = cfpb_features['Website for Consumer'].fillna('')

# Keep one row per card
cfpb_features = cfpb_features.groupby('card_name').first().reset_index()

# Clean website URLs - ensure they start with http:// or https://
def clean_website(url):
    if pd.isna(url) or url == '':
        return ''
    url_str = str(url).strip()
    if url_str and not url_str.startswith(('http://', 'https://')):
        return f'https://{url_str}'
    return url_str

cfpb_features['Website'] = cfpb_features['Website'].apply(clean_website)

# Save to CSV for easy loading
cfpb_features[['card_name', 'Annual_Fee', 'Late_Fee', 'Website']].to_csv('cfpb_features.csv', index=False)

print(f"✅ CFPB features saved for {len(cfpb_features)} cards")
print(f"\nCards with CFPB data:")
for idx, row in cfpb_features.iterrows():
    print(f"  • {row['card_name']}: ${row['Annual_Fee']:.0f} annual fee")

