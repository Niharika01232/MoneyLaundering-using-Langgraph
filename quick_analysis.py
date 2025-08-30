import pandas as pd
import numpy as np
from collections import defaultdict

# Load data
df = pd.read_csv('Big_Black_Money_Dataset (1).csv')
print('🚨 MONEY LAUNDERING DETECTION RESULTS 🚨')
print('=' * 50)
print(f'Total Transactions: {len(df)}')
print(f'Unique Persons: {df["Person Involved"].nunique()}')
print(f'Unique Countries: {df["Country"].nunique()}')
print(f'Unique Banks: {df["Financial Institution"].nunique()}')

# High-risk analysis
high_risk = df[df['Money Laundering Risk Score'] >= 7]
print(f'\n🔴 HIGH-RISK TRANSACTIONS (Score >= 7): {len(high_risk)}')

# Top high-risk persons
person_risk = df.groupby('Person Involved')['Money Laundering Risk Score'].agg(['mean', 'count']).reset_index()
person_risk = person_risk.sort_values('mean', ascending=False)
print('\n🚨 TOP 10 HIGH-RISK PERSONS:')
for i, (_, row) in enumerate(person_risk.head(10).iterrows()):
    print(f'{i+1}. {row["Person Involved"]} - Avg Risk: {row["mean"]:.2f}/10, Transactions: {row["count"]}')

# Shell company analysis
shell_companies = df[df['Shell Companies Involved'] > 0]
print(f'\n🏢 SHELL COMPANY INVOLVEMENT: {len(shell_companies)} transactions')

# Tax haven analysis
tax_havens = ['Panama', 'Bahamas', 'Cayman Islands', 'Switzerland', 'Luxembourg']
tax_haven_txs = df[df['Tax Haven Country'].isin(tax_havens)]
print(f'\n🏝️ TAX HAVEN TRANSACTIONS: {len(tax_haven_txs)}')

# Amount analysis
print(f'\n💰 AMOUNT ANALYSIS:')
print(f'Total Amount: ${df["Amount (USD)"].sum():,.2f}')
print(f'Average Amount: ${df["Amount (USD)"].mean():,.2f}')
print(f'Max Amount: ${df["Amount (USD)"].max():,.2f}')

# Geographic hotspots
print(f'\n🌍 TOP 5 HIGH-RISK COUNTRIES:')
country_risk = df.groupby('Country')['Money Laundering Risk Score'].mean().sort_values(ascending=False)
for i, (country, risk) in enumerate(country_risk.head(5).items()):
    print(f'{i+1}. {country} - Avg Risk: {risk:.2f}/10')

print('\n✅ ANALYSIS COMPLETE!')
