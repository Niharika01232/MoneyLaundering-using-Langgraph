import pandas as pd
import numpy as np
import networkx as nx
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
import warnings
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import json
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
warnings.filterwarnings('ignore')

class AdvancedAMDetector:
    def __init__(self, data_path):
        """Advanced Anti-Money Laundering Detection System"""
        self.data_path = data_path
        self.df = None
        self.transaction_graph = None
        self.suspicious_patterns = {}
        self.risk_scores = {}
        self.clusters = {}
        
    def load_data(self):
        """Load and preprocess transaction data"""
        print("📊 Loading transaction data...")
        self.df = pd.read_csv(self.data_path)
        
        # Convert date column
        if 'Date of Transaction' in self.df.columns:
            self.df['Date of Transaction'] = pd.to_datetime(self.df['Date of Transaction'])
            self.df['date'] = self.df['Date of Transaction'].dt.date
            self.df['hour'] = self.df['Date of Transaction'].dt.hour
            self.df['day_of_week'] = self.df['Date of Transaction'].dt.dayofweek
            self.df['month'] = self.df['Date of Transaction'].dt.month
            self.df['year'] = self.df['Date of Transaction'].dt.year
        
        print(f"✅ Loaded {len(self.df)} transactions")
        return self.df
    
    def detect_complex_patterns(self):
        """Detect complex money laundering patterns"""
        print("\n🔍 Detecting Complex Money Laundering Patterns...")
        
        patterns = {
            'round_tripping': self._detect_round_tripping(),
            'layering': self._detect_layering(),
            'smurfing': self._detect_smurfing(),
            'structuring': self._detect_structuring(),
            'shell_company_patterns': self._detect_shell_companies(),
            'rapid_movement': self._detect_rapid_movement(),
            'cross_border_anomalies': self._detect_cross_border_anomalies(),
            'temporal_anomalies': self._detect_temporal_anomalies(),
            'amount_anomalies': self._detect_amount_anomalies()
        }
        
        self.suspicious_patterns = patterns
        return patterns
    
    def _detect_round_tripping(self):
        """Enhanced round-tripping detection"""
        print("  🔄 Detecting round-tripping patterns...")
        
        round_trips = []
        person_flows = defaultdict(list)
        
        for _, row in self.df.iterrows():
            person = row['Person Involved']
            person_flows[person].append({
                'amount': row['Amount (USD)'],
                'from_country': row['Country'],
                'to_country': row['Destination Country'],
                'date': row['Date of Transaction'],
                'tx_id': row['Transaction ID'],
                'bank': row['Financial Institution']
            })
        
        for person, flows in person_flows.items():
            if len(flows) < 2:
                continue
            
            # Look for circular flows
            for i, flow1 in enumerate(flows):
                for j, flow2 in enumerate(flows[i+1:], i+1):
                    # Check for round trips
                    if (flow1['from_country'] == flow2['to_country'] and 
                        flow1['to_country'] == flow2['from_country']):
                        
                        time_diff = abs((flow2['date'] - flow1['date']).days)
                        amount_ratio = min(flow1['amount'], flow2['amount']) / max(flow1['amount'], flow2['amount'])
                        
                        if time_diff <= 90 and amount_ratio > 0.7:  # Within 90 days, similar amounts
                            risk_score = min(10, 6 + (90 - time_diff) // 10 + int(amount_ratio * 3))
                            
                            round_trips.append({
                                'person': person,
                                'first_tx': flow1,
                                'second_tx': flow2,
                                'time_gap_days': time_diff,
                                'amount_ratio': amount_ratio,
                                'risk_score': risk_score,
                                'pattern_type': 'round_tripping'
                            })
        
        return round_trips
    
    def _detect_layering(self):
        """Enhanced layering detection"""
        print("  📚 Detecting layering patterns...")
        
        layering_patterns = []
        
        # Group by person and analyze transaction chains
        for person in self.df['Person Involved'].unique():
            person_txs = self.df[self.df['Person Involved'] == person].sort_values('Date of Transaction')
            
            if len(person_txs) < 3:
                continue
            
            # Look for chains of transactions
            for i in range(len(person_txs) - 2):
                tx1 = person_txs.iloc[i]
                tx2 = person_txs.iloc[i+1]
                tx3 = person_txs.iloc[i+2]
                
                # Check if transactions form a chain
                if (tx1['Destination Country'] == tx2['Country'] and 
                    tx2['Destination Country'] == tx3['Country']):
                    
                    time_span = (tx3['Date of Transaction'] - tx1['Date of Transaction']).days
                    
                    if time_span <= 30:  # Chain within 30 days
                        layering_patterns.append({
                            'person': person,
                            'chain_length': 3,
                            'time_span_days': time_span,
                            'total_amount': tx1['Amount (USD)'] + tx2['Amount (USD)'] + tx3['Amount (USD)'],
                            'countries_involved': [tx1['Country'], tx1['Destination Country'], 
                                                 tx2['Destination Country'], tx3['Destination Country']],
                            'transaction_ids': [tx1['Transaction ID'], tx2['Transaction ID'], tx3['Transaction ID']],
                            'risk_score': min(10, 5 + (30 - time_span) // 5),
                            'pattern_type': 'layering'
                        })
        
        return layering_patterns
    
    def _detect_smurfing(self):
        """Enhanced smurfing detection"""
        print("  🐛 Detecting smurfing patterns...")
        
        REPORTING_THRESHOLD = 10000
        smurfing_patterns = []
        
        # Group by person and analyze patterns
        person_stats = self.df.groupby('Person Involved').agg({
            'Amount (USD)': ['count', 'sum', 'mean', 'max', 'min'],
            'Date of Transaction': ['min', 'max'],
            'Transaction ID': list
        }).reset_index()
        
        person_stats.columns = ['person', 'tx_count', 'total_amount', 'avg_amount', 'max_amount', 'min_amount', 
                              'first_date', 'last_date', 'tx_ids']
        
        for _, row in person_stats.iterrows():
            # Multiple small transactions below threshold
            if (row['tx_count'] >= 3 and 
                row['max_amount'] < REPORTING_THRESHOLD and 
                row['total_amount'] > REPORTING_THRESHOLD):
                
                time_span = (row['last_date'] - row['first_date']).days
                frequency = row['tx_count'] / max(1, time_span)  # transactions per day
                
                risk_score = min(10, 4 + row['tx_count'] // 2 + int(frequency * 2))
                
                smurfing_patterns.append({
                    'person': row['person'],
                    'transaction_count': row['tx_count'],
                    'total_amount': row['total_amount'],
                    'average_amount': row['avg_amount'],
                    'max_amount': row['max_amount'],
                    'time_span_days': time_span,
                    'frequency_per_day': frequency,
                    'transaction_ids': row['tx_ids'],
                    'risk_score': risk_score,
                    'pattern_type': 'smurfing'
                })
        
        return smurfing_patterns
    
    def _detect_structuring(self):
        """Detect structuring patterns (avoiding reporting thresholds)"""
        print("  ��️ Detecting structuring patterns...")
        
        structuring_patterns = []
        
        # Group by person and date
        person_daily = self.df.groupby(['Person Involved', 'date']).agg({
            'Amount (USD)': ['count', 'sum'],
            'Transaction ID': list
        }).reset_index()
        
        person_daily.columns = ['person', 'date', 'tx_count', 'daily_total', 'tx_ids']
        
        for _, row in person_daily.iterrows():
            # Multiple transactions on same day totaling near threshold
            if row['tx_count'] >= 2 and 9000 <= row['daily_total'] <= 11000:
                structuring_patterns.append({
                    'person': row['person'],
                    'date': row['date'],
                    'transaction_count': row['tx_count'],
                    'daily_total': row['daily_total'],
                    'transaction_ids': row['tx_ids'],
                    'risk_score': min(10, 6 + row['tx_count']),
                    'pattern_type': 'structuring'
                })
        
        return structuring_patterns
    
    def _detect_shell_companies(self):
        """Detect shell company patterns"""
        print("  🏢 Detecting shell company patterns...")
        
        shell_patterns = []
        
        # Analyze shell company involvement
        shell_txs = self.df[self.df['Shell Companies Involved'] > 0]
        
        for person in shell_txs['Person Involved'].unique():
            person_shell_txs = shell_txs[shell_txs['Person Involved'] == person]
            
            if len(person_shell_txs) >= 2:
                total_amount = person_shell_txs['Amount (USD)'].sum()
                shell_count = person_shell_txs['Shell Companies Involved'].sum()
                
                shell_patterns.append({
                    'person': person,
                    'shell_transactions': len(person_shell_txs),
                    'total_amount': total_amount,
                    'shell_companies_involved': shell_count,
                    'transaction_ids': person_shell_txs['Transaction ID'].tolist(),
                    'risk_score': min(10, 7 + len(person_shell_txs) + shell_count),
                    'pattern_type': 'shell_companies'
                })
        
        return shell_patterns
    
    def _detect_rapid_movement(self):
        """Detect rapid money movement patterns"""
        print("  ⚡ Detecting rapid movement patterns...")
        
        rapid_patterns = []
        
        for person in self.df['Person Involved'].unique():
            person_txs = self.df[self.df['Person Involved'] == person].sort_values('Date of Transaction')
            
            if len(person_txs) < 2:
                continue
            
            # Check for rapid successive transactions
            for i in range(len(person_txs) - 1):
                time_diff = (person_txs.iloc[i+1]['Date of Transaction'] - 
                           person_txs.iloc[i]['Date of Transaction']).total_seconds() / 3600
                
                if time_diff < 24:  # Within 24 hours
                    rapid_patterns.append({
                        'person': person,
                        'transaction1': person_txs.iloc[i]['Transaction ID'],
                        'transaction2': person_txs.iloc[i+1]['Transaction ID'],
                        'time_gap_hours': time_diff,
                        'amount1': person_txs.iloc[i]['Amount (USD)'],
                        'amount2': person_txs.iloc[i+1]['Amount (USD)'],
                        'risk_score': min(10, 5 + int(24/time_diff)),
                        'pattern_type': 'rapid_movement'
                    })
        
        return rapid_patterns
    
    def _detect_cross_border_anomalies(self):
        """Detect cross-border transaction anomalies"""
        print("  🌍 Detecting cross-border anomalies...")
        
        cross_border_patterns = []
        
        # High-risk country combinations
        high_risk_countries = ['Panama', 'Bahamas', 'Cayman Islands', 'Switzerland', 
                              'Luxembourg', 'Singapore', 'Hong Kong', 'Mauritius']
        
        # Tax haven countries
        tax_havens = ['Panama', 'Bahamas', 'Cayman Islands', 'Bermuda', 'British Virgin Islands']
        
        for person in self.df['Person Involved'].unique():
            person_txs = self.df[self.df['Person Involved'] == person]
            
            # High-risk country transactions
            high_risk_txs = person_txs[
                (person_txs['Country'].isin(high_risk_countries)) | 
                (person_txs['Destination Country'].isin(high_risk_countries))
            ]
            
            # Tax haven transactions
            tax_haven_txs = person_txs[
                (person_txs['Country'].isin(tax_havens)) | 
                (person_txs['Destination Country'].isin(tax_havens))
            ]
            
            if len(high_risk_txs) >= 2 or len(tax_haven_txs) >= 1:
                total_amount = high_risk_txs['Amount (USD)'].sum() + tax_haven_txs['Amount (USD)'].sum()
                
                cross_border_patterns.append({
                    'person': person,
                    'high_risk_transactions': len(high_risk_txs),
                    'tax_haven_transactions': len(tax_haven_txs),
                    'total_amount': total_amount,
                    'countries_involved': list(set(high_risk_txs['Country'].tolist() + 
                                                  high_risk_txs['Destination Country'].tolist() +
                                                  tax_haven_txs['Country'].tolist() + 
                                                  tax_haven_txs['Destination Country'].tolist())),
                    'risk_score': min(10, 6 + len(high_risk_txs) + len(tax_haven_txs) * 2),
                    'pattern_type': 'cross_border_anomalies'
                })
        
        return cross_border_patterns
    
    def _detect_temporal_anomalies(self):
        """Detect temporal anomalies"""
        print("  ⏰ Detecting temporal anomalies...")
        
        temporal_patterns = []
        
        # Analyze transaction timing patterns
        for person in self.df['Person Involved'].unique():
            person_txs = self.df[self.df['Person Involved'] == person]
            
            if len(person_txs) < 3:
                continue
            
            # Check for unusual hours (late night/early morning)
            unusual_hours = person_txs[
                (person_txs['hour'] < 6) | (person_txs['hour'] > 22)
            ]
            
            # Check for weekend transactions
            weekend_txs = person_txs[person_txs['day_of_week'] >= 5]
            
            if len(unusual_hours) >= 2 or len(weekend_txs) >= 3:
                temporal_patterns.append({
                    'person': person,
                    'unusual_hour_transactions': len(unusual_hours),
                    'weekend_transactions': len(weekend_txs),
                    'total_transactions': len(person_txs),
                    'risk_score': min(10, 4 + len(unusual_hours) + len(weekend_txs) // 2),
                    'pattern_type': 'temporal_anomalies'
                })
        
        return temporal_patterns
    
    def _detect_amount_anomalies(self):
        """Detect amount-based anomalies"""
        print("  💰 Detecting amount anomalies...")
        
        amount_patterns = []
        
        # Calculate amount statistics by person
        person_amounts = self.df.groupby('Person Involved')['Amount (USD)'].agg([
            'count', 'sum', 'mean', 'std', 'min', 'max'
        ]).reset_index()
        
        # Detect outliers using statistical methods
        for _, row in person_amounts.iterrows():
            if row['count'] >= 3:  # Need multiple transactions
                # Check for unusual amount patterns
                if row['std'] > row['mean'] * 0.5:  # High variance
                    amount_patterns.append({
                        'person': row['Person Involved'],
                        'transaction_count': row['count'],
                        'total_amount': row['sum'],
                        'mean_amount': row['mean'],
                        'std_amount': row['std'],
                        'amount_variance': row['std'] / row['mean'],
                        'risk_score': min(10, 5 + int(row['std'] / row['mean'] * 5)),
                        'pattern_type': 'amount_anomalies'
                    })
        
        return amount_patterns
    
    def cluster_analysis(self):
        """Perform clustering analysis to identify groups of similar behavior"""
        print("\n🔬 Performing Clustering Analysis...")
        
        # Prepare features for clustering
        features = []
        person_ids = []
        
        for person in self.df['Person Involved'].unique():
            person_txs = self.df[self.df['Person Involved'] == person]
            
            if len(person_txs) >= 2:
                features.append([
                    len(person_txs),  # transaction count
                    person_txs['Amount (USD)'].sum(),  # total amount
                    person_txs['Amount (USD)'].mean(),  # average amount
                    person_txs['Amount (USD)'].std(),  # amount variance
                    len(person_txs['Country'].unique()),  # unique countries
                    len(person_txs['Financial Institution'].unique()),  # unique banks
                    person_txs['Shell Companies Involved'].sum(),  # shell companies
                    (person_txs['day_of_week'] >= 5).sum()  # weekend transactions
                ])
                person_ids.append(person)
        
        if len(features) < 2:
            print("  ⚠️ Insufficient data for clustering")
            return {}
        
        # Normalize features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        # Perform clustering
        clustering = DBSCAN(eps=0.5, min_samples=2)
        clusters = clustering.fit_predict(features_scaled)
        
        # Group results
        cluster_results = defaultdict(list)
        for person, cluster_id in zip(person_ids, clusters):
            if cluster_id != -1:  # Not noise
                cluster_results[f"Cluster_{cluster_id}"].append(person)
        
        self.clusters = dict(cluster_results)
        print(f"  ✅ Identified {len(cluster_results)} clusters")
        return dict(cluster_results)
    
    def calculate_comprehensive_risk_scores(self):
        """Calculate comprehensive risk scores"""
        print("\n📊 Calculating Comprehensive Risk Scores...")
        
        # Get all pattern detections
        patterns = self.detect_complex_patterns()
        
        # Aggregate risks by person
        person_risks = defaultdict(lambda: {
            'patterns': [],
            'total_risk': 0,
            'pattern_count': 0,
            'high_risk_patterns': 0
        })
        
        # Process each pattern type
        for pattern_type, pattern_list in patterns.items():
            for pattern in pattern_list:
                person = pattern['person']
                risk_score = pattern['risk_score']
                
                person_risks[person]['patterns'].append({
                    'type': pattern_type,
                    'risk_score': risk_score,
                    'details': pattern
                })
                person_risks[person]['total_risk'] += risk_score
                person_risks[person]['pattern_count'] += 1
                
                if risk_score >= 7:
                    person_risks[person]['high_risk_patterns'] += 1
        
        # Calculate final risk scores with weights
        final_risk_scores = {}
        for person, risk_info in person_risks.items():
            if risk_info['pattern_count'] > 0:
                # Weighted risk calculation
                base_risk = risk_info['total_risk'] / risk_info['pattern_count']
                pattern_multiplier = 1 + (risk_info['pattern_count'] - 1) * 0.2
                high_risk_bonus = risk_info['high_risk_patterns'] * 0.5
                
                final_risk = min(10, (base_risk * pattern_multiplier) + high_risk_bonus)
                
                final_risk_scores[person] = {
                    'risk_score': final_risk,
                    'pattern_count': risk_info['pattern_count'],
                    'high_risk_patterns': risk_info['high_risk_patterns'],
                    'patterns': risk_info['patterns']
                }
        
        # Sort by risk score
        sorted_risks = sorted(final_risk_scores.items(), 
                            key=lambda x: x[1]['risk_score'], reverse=True)
        
        self.risk_scores = dict(sorted_risks)
        print(f"  ✅ Calculated risk scores for {len(final_risk_scores)} entities")
        return self.risk_scores
    
    def generate_advanced_report(self, output_file="advanced_aml_report.json"):
        """Generate advanced JSON report with all findings"""
        print(f"\n📋 Generating Advanced Report: {output_file}")
        
        # Ensure all analyses are complete
        risk_scores = self.calculate_comprehensive_risk_scores()
        clusters = self.cluster_analysis()
        
        # Compile comprehensive report
        report = {
            'metadata': {
                'report_generated': datetime.now().isoformat(),
                'dataset_path': self.data_path,
                'total_transactions': len(self.df),
                'unique_entities': len(self.df['Person Involved'].unique()),
                'date_range': {
                    'start': self.df['Date of Transaction'].min().isoformat(),
                    'end': self.df['Date of Transaction'].max().isoformat()
                }
            },
            'risk_analysis': {
                'high_risk_entities': [
                    {
                        'person': person,
                        'risk_score': info['risk_score'],
                        'pattern_count': info['pattern_count'],
                        'high_risk_patterns': info['high_risk_patterns'],
                        'patterns': info['patterns']
                    }
                    for person, info in list(risk_scores.items())[:20]
                ],
                'risk_distribution': {
                    'very_high_risk': len([p for p, info in risk_scores.items() if info['risk_score'] >= 8]),
                    'high_risk': len([p for p, info in risk_scores.items() if 6 <= info['risk_score'] < 8]),
                    'medium_risk': len([p for p, info in risk_scores.items() if 4 <= info['risk_score'] < 6]),
                    'low_risk': len([p for p, info in risk_scores.items() if info['risk_score'] < 4])
                }
            },
            'pattern_detection': {
                pattern_type: len(pattern_list) 
                for pattern_type, pattern_list in self.suspicious_patterns.items()
            },
            'clustering_analysis': {
                cluster_id: {
                    'member_count': len(members),
                    'members': members[:10]  # Limit to first 10 members
                }
                for cluster_id, members in clusters.items()
            },
            'investigation_priorities': {
                'immediate_action': [
                    person for person, info in list(risk_scores.items())[:5]
                    if info['risk_score'] >= 8
                ],
                'high_priority': [
                    person for person, info in list(risk_scores.items())[:10]
                    if 6 <= info['risk_score'] < 8
                ],
                'monitoring': [
                    person for person, info in list(risk_scores.items())[:20]
                    if 4 <= info['risk_score'] < 6
                ]
            }
        }
        
        # Save report
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"  ✅ Advanced report saved to {output_file}")
        return output_file
    
    def create_interactive_dashboard(self, output_file="aml_dashboard.html"):
        """Create interactive dashboard using Plotly"""
        print(f"\n📊 Creating Interactive Dashboard: {output_file}")
        
        risk_scores = self.calculate_comprehensive_risk_scores()
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Risk Score Distribution', 'Top High-Risk Entities', 
                          'Pattern Detection Summary', 'Transaction Timeline'),
            specs=[[{"type": "histogram"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "scatter"}]]
        )
        
        # 1. Risk Score Distribution
        risk_values = [info['risk_score'] for info in risk_scores.values()]
        fig.add_trace(
            go.Histogram(x=risk_values, nbinsx=20, name="Risk Distribution"),
            row=1, col=1
        )
        
        # 2. Top High-Risk Entities
        top_entities = list(risk_scores.items())[:10]
        fig.add_trace(
            go.Bar(x=[entity[0] for entity in top_entities], 
                  y=[entity[1]['risk_score'] for entity in top_entities],
                  name="Top Risk Entities"),
            row=1, col=2
        )
        
        # 3. Pattern Detection Summary
        pattern_counts = {
            pattern_type: len(pattern_list) 
            for pattern_type, pattern_list in self.suspicious_patterns.items()
        }
        fig.add_trace(
            go.Bar(x=list(pattern_counts.keys()), 
                  y=list(pattern_counts.values()),
                  name="Pattern Counts"),
            row=2, col=1
        )
        
        # 4. Transaction Timeline
        daily_txs = self.df.groupby('date').size().reset_index()
        fig.add_trace(
            go.Scatter(x=daily_txs['date'], y=daily_txs[0],
                      mode='lines', name="Daily Transactions"),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title="Anti-Money Laundering Detection Dashboard",
            height=800,
            showlegend=False
        )
        
        # Save dashboard
        fig.write_html(output_file)
        print(f"  ✅ Interactive dashboard saved to {output_file}")
        return output_file

def main():
    """Main function to run the advanced AML detection system"""
    print("🚨 ADVANCED ANTI-MONEY LAUNDERING DETECTION SYSTEM 🚨")
    print("=" * 70)
    
    # Initialize detector
    detector = AdvancedAMDetector("Big_Black_Money_Dataset (1).csv")
    
    # Load data
    detector.load_data()
    
    # Run comprehensive analysis
    print("\n🔍 Running Advanced Pattern Detection...")
    detector.detect_complex_patterns()
    
    # Generate reports
    json_report = detector.generate_advanced_report()
    dashboard = detector.create_interactive_dashboard()
    
    # Display summary
    risk_scores = detector.calculate_comprehensive_risk_scores()
    
    print(f"\n✅ Analysis Complete!")
    print(f"📄 JSON Report: {json_report}")
    print(f"📊 Dashboard: {dashboard}")
    
    print(f"\n🚨 TOP 10 HIGH-RISK ENTITIES:")
    print("-" * 50)
    for i, (person, risk_info) in enumerate(list(risk_scores.items())[:10]):
        print(f"{i+1:2d}. {person:<20} - Risk: {risk_info['risk_score']:.2f}/10 "
              f"(Patterns: {risk_info['pattern_count']})")

if __name__ == "__main__":
    main()
