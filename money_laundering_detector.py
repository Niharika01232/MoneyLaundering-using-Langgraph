import pandas as pd
import numpy as np
import networkx as nx
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
import warnings
warnings.filterwarnings('ignore')

class MoneyLaunderingDetector:
    def __init__(self, data_path):
        """Initialize the Money Laundering Detection System"""
        self.data_path = data_path
        self.df = None
        self.transaction_graph = None
        self.suspicious_patterns = []
        self.risk_scores = {}
        
    def load_data(self):
        """Load and preprocess transaction data"""
        print("Loading transaction data...")
        self.df = pd.read_csv(self.data_path)
        
        # Convert date column
        if 'Date of Transaction' in self.df.columns:
            self.df['Date of Transaction'] = pd.to_datetime(self.df['Date of Transaction'])
            self.df['date'] = self.df['Date of Transaction'].dt.date
            self.df['hour'] = self.df['Date of Transaction'].dt.hour
            self.df['day_of_week'] = self.df['Date of Transaction'].dt.dayofweek
        
        print(f"Loaded {len(self.df)} transactions")
        return self.df
    
    def detect_round_tripping(self):
        """Detect round-tripping patterns (money going out and coming back)"""
        print("\n=== Detecting Round-Tripping Patterns ===")
        
        # Group by person and analyze transaction flows
        person_flows = defaultdict(list)
        
        for _, row in self.df.iterrows():
            person = row['Person Involved']
            amount = row['Amount (USD)']
            country = row['Country']
            dest_country = row['Destination Country']
            date = row['Date of Transaction']
            
            person_flows[person].append({
                'amount': amount,
                'from_country': country,
                'to_country': dest_country,
                'date': date,
                'transaction_id': row['Transaction ID']
            })
        
        round_trip_suspicious = []
        
        for person, flows in person_flows.items():
            if len(flows) < 2:
                continue
                
            # Look for patterns where money flows out and back
            for i, flow1 in enumerate(flows):
                for j, flow2 in enumerate(flows[i+1:], i+1):
                    # Check if money flows from A to B, then B to A
                    if (flow1['from_country'] == flow2['to_country'] and 
                        flow1['to_country'] == flow2['from_country']):
                        
                        time_diff = abs((flow2['date'] - flow1['date']).days)
                        
                        # Flag if round trip happens within 30 days
                        if time_diff <= 30:
                            round_trip_suspicious.append({
                                'person': person,
                                'first_transaction': flow1,
                                'second_transaction': flow2,
                                'time_gap_days': time_diff,
                                'total_amount': flow1['amount'] + flow2['amount'],
                                'risk_score': min(10, 5 + (30 - time_diff) // 5)
                            })
        
        print(f"Found {len(round_trip_suspicious)} round-tripping patterns")
        return round_trip_suspicious
    
    def detect_layering_patterns(self):
        """Detect layering patterns (multiple small transactions to obscure origin)"""
        print("\n=== Detecting Layering Patterns ===")
        
        # Group by person and date
        person_daily = self.df.groupby(['Person Involved', 'date']).agg({
            'Amount (USD)': ['count', 'sum', 'mean', 'std'],
            'Transaction ID': list,
            'Country': list,
            'Destination Country': list
        }).reset_index()
        
        person_daily.columns = ['person', 'date', 'tx_count', 'total_amount', 'avg_amount', 'std_amount', 'tx_ids', 'countries', 'dest_countries']
        
        # Flag suspicious layering patterns
        layering_suspicious = []
        
        for _, row in person_daily.iterrows():
            # Multiple small transactions on same day
            if row['tx_count'] >= 5 and row['avg_amount'] < 10000:
                layering_suspicious.append({
                    'person': row['person'],
                    'date': row['date'],
                    'transaction_count': row['tx_count'],
                    'total_amount': row['total_amount'],
                    'average_amount': row['avg_amount'],
                    'transaction_ids': row['tx_ids'],
                    'risk_score': min(10, 3 + row['tx_count'] // 2)
                })
        
        print(f"Found {len(layering_suspicious)} layering patterns")
        return layering_suspicious
    
    def detect_smurfing_patterns(self):
        """Detect smurfing patterns (multiple small transactions below reporting threshold)"""
        print("\n=== Detecting Smurfing Patterns ===")
        
        # Define reporting threshold (typically $10,000)
        REPORTING_THRESHOLD = 10000
        
        # Group by person and analyze transaction patterns
        person_patterns = self.df.groupby('Person Involved').agg({
            'Amount (USD)': ['count', 'sum', 'mean', 'max'],
            'Date of Transaction': ['min', 'max'],
            'Transaction ID': list
        }).reset_index()
        
        person_patterns.columns = ['person', 'tx_count', 'total_amount', 'avg_amount', 'max_amount', 'first_date', 'last_date', 'tx_ids']
        
        smurfing_suspicious = []
        
        for _, row in person_patterns.iterrows():
            # Multiple transactions, all below threshold
            if (row['tx_count'] >= 3 and 
                row['max_amount'] < REPORTING_THRESHOLD and 
                row['total_amount'] > REPORTING_THRESHOLD):
                
                # Calculate time span
                time_span = (row['last_date'] - row['first_date']).days
                
                smurfing_suspicious.append({
                    'person': row['person'],
                    'transaction_count': row['tx_count'],
                    'total_amount': row['total_amount'],
                    'average_amount': row['avg_amount'],
                    'max_amount': row['max_amount'],
                    'time_span_days': time_span,
                    'transaction_ids': row['tx_ids'],
                    'risk_score': min(10, 4 + row['tx_count'] // 3)
                })
        
        print(f"Found {len(smurfing_suspicious)} smurfing patterns")
        return smurfing_suspicious
    
    def build_transaction_network(self):
        """Build a network graph of transactions between entities"""
        print("\n=== Building Transaction Network ===")
        
        self.transaction_graph = nx.DiGraph()
        
        # Add nodes for all entities
        for _, row in self.df.iterrows():
            person = row['Person Involved']
            bank = row['Financial Institution']
            country = row['Country']
            dest_country = row['Destination Country']
            
            # Add nodes
            self.transaction_graph.add_node(person, type='person')
            self.transaction_graph.add_node(bank, type='bank')
            self.transaction_graph.add_node(country, type='country')
            self.transaction_graph.add_node(dest_country, type='country')
            
            # Add edges
            self.transaction_graph.add_edge(person, bank, 
                                          amount=row['Amount (USD)'],
                                          date=row['Date of Transaction'],
                                          tx_id=row['Transaction ID'])
            self.transaction_graph.add_edge(bank, dest_country,
                                          amount=row['Amount (USD)'],
                                          date=row['Date of Transaction'],
                                          tx_id=row['Transaction ID'])
        
        print(f"Network built with {self.transaction_graph.number_of_nodes()} nodes and {self.transaction_graph.number_of_edges()} edges")
        return self.transaction_graph
    
    def detect_network_anomalies(self):
        """Detect anomalies in the transaction network"""
        print("\n=== Detecting Network Anomalies ===")
        
        if self.transaction_graph is None:
            self.build_transaction_network()
        
        network_anomalies = []
        
        # Calculate centrality measures
        degree_centrality = nx.degree_centrality(self.transaction_graph)
        betweenness_centrality = nx.betweenness_centrality(self.transaction_graph)
        
        # Find highly connected nodes (potential hubs)
        high_degree_nodes = [node for node, degree in degree_centrality.items() 
                           if degree > np.percentile(list(degree_centrality.values()), 95)]
        
        # Find bridge nodes (high betweenness)
        high_betweenness_nodes = [node for node, betweenness in betweenness_centrality.items() 
                                 if betweenness > np.percentile(list(betweenness_centrality.values()), 95)]
        
        # Detect shell company patterns
        shell_companies = self.df[self.df['Shell Companies Involved'] > 0]['Financial Institution'].unique()
        
        for company in shell_companies:
            if company in self.transaction_graph:
                neighbors = list(self.transaction_graph.neighbors(company))
                if len(neighbors) > 5:  # High connectivity
                    network_anomalies.append({
                        'type': 'shell_company_hub',
                        'entity': company,
                        'neighbor_count': len(neighbors),
                        'risk_score': min(10, 6 + len(neighbors) // 2)
                    })
        
        print(f"Found {len(network_anomalies)} network anomalies")
        return network_anomalies
    
    def detect_temporal_patterns(self):
        """Detect suspicious temporal patterns"""
        print("\n=== Detecting Temporal Patterns ===")
        
        temporal_suspicious = []
        
        # Group by person and analyze timing patterns
        for person in self.df['Person Involved'].unique():
            person_txs = self.df[self.df['Person Involved'] == person].sort_values('Date of Transaction')
            
            if len(person_txs) < 2:
                continue
            
            # Check for rapid successive transactions
            for i in range(len(person_txs) - 1):
                time_diff = (person_txs.iloc[i+1]['Date of Transaction'] - 
                           person_txs.iloc[i]['Date of Transaction']).total_seconds() / 3600
                
                # Flag transactions within 1 hour
                if time_diff < 1:
                    temporal_suspicious.append({
                        'person': person,
                        'transaction1': person_txs.iloc[i]['Transaction ID'],
                        'transaction2': person_txs.iloc[i+1]['Transaction ID'],
                        'time_gap_hours': time_diff,
                        'amount1': person_txs.iloc[i]['Amount (USD)'],
                        'amount2': person_txs.iloc[i+1]['Amount (USD)'],
                        'risk_score': min(10, 7 + int(1/time_diff))
                    })
        
        print(f"Found {len(temporal_suspicious)} temporal anomalies")
        return temporal_suspicious
    
    def detect_geographic_patterns(self):
        """Detect suspicious geographic patterns"""
        print("\n=== Detecting Geographic Patterns ===")
        
        geographic_suspicious = []
        
        # High-risk country combinations
        high_risk_countries = ['Panama', 'Bahamas', 'Cayman Islands', 'Switzerland', 'Luxembourg']
        
        # Group by person and analyze geographic patterns
        for person in self.df['Person Involved'].unique():
            person_txs = self.df[self.df['Person Involved'] == person]
            
            # Count transactions involving high-risk countries
            high_risk_txs = person_txs[
                (person_txs['Country'].isin(high_risk_countries)) | 
                (person_txs['Destination Country'].isin(high_risk_countries))
            ]
            
            if len(high_risk_txs) >= 2:
                total_amount = high_risk_txs['Amount (USD)'].sum()
                geographic_suspicious.append({
                    'person': person,
                    'high_risk_transactions': len(high_risk_txs),
                    'total_amount': total_amount,
                    'countries_involved': list(set(high_risk_txs['Country'].tolist() + 
                                                  high_risk_txs['Destination Country'].tolist())),
                    'transaction_ids': high_risk_txs['Transaction ID'].tolist(),
                    'risk_score': min(10, 5 + len(high_risk_txs))
                })
        
        print(f"Found {len(geographic_suspicious)} geographic anomalies")
        return geographic_suspicious
    
    def calculate_risk_scores(self):
        """Calculate comprehensive risk scores for all entities"""
        print("\n=== Calculating Risk Scores ===")
        
        # Get all detection results
        round_tripping = self.detect_round_tripping()
        layering = self.detect_layering_patterns()
        smurfing = self.detect_smurfing_patterns()
        network_anomalies = self.detect_network_anomalies()
        temporal = self.detect_temporal_patterns()
        geographic = self.detect_geographic_patterns()
        
        # Aggregate risk scores by person
        person_risks = defaultdict(list)
        
        # Round tripping risks
        for pattern in round_tripping:
            person_risks[pattern['person']].append(pattern['risk_score'])
        
        # Layering risks
        for pattern in layering:
            person_risks[pattern['person']].append(pattern['risk_score'])
        
        # Smurfing risks
        for pattern in smurfing:
            person_risks[pattern['person']].append(pattern['risk_score'])
        
        # Temporal risks
        for pattern in temporal:
            person_risks[pattern['person']].append(pattern['risk_score'])
        
        # Geographic risks
        for pattern in geographic:
            person_risks[pattern['person']].append(pattern['risk_score'])
        
        # Calculate final risk scores
        final_risk_scores = {}
        for person, risks in person_risks.items():
            if risks:
                # Weighted average with higher weights for more severe patterns
                final_risk_scores[person] = {
                    'risk_score': min(10, np.mean(risks) + len(risks) * 0.5),
                    'pattern_count': len(risks),
                    'patterns': risks
                }
        
        # Sort by risk score
        sorted_risks = sorted(final_risk_scores.items(), 
                            key=lambda x: x[1]['risk_score'], reverse=True)
        
        print(f"Calculated risk scores for {len(final_risk_scores)} entities")
        return dict(sorted_risks)
    
    def generate_report(self, output_file="money_laundering_report.txt"):
        """Generate comprehensive investigation report"""
        print(f"\n=== Generating Report: {output_file} ===")
        
        risk_scores = self.calculate_risk_scores()
        
        with open(output_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("MONEY LAUNDERING PATTERN DETECTION REPORT\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Dataset: {self.data_path}\n")
            f.write(f"Total Transactions: {len(self.df)}\n\n")
            
            # High-risk entities
            f.write("HIGH-RISK ENTITIES (Top 10)\n")
            f.write("-" * 40 + "\n")
            for i, (person, risk_info) in enumerate(list(risk_scores.items())[:10]):
                f.write(f"{i+1}. {person}\n")
                f.write(f"   Risk Score: {risk_info['risk_score']:.2f}/10\n")
                f.write(f"   Pattern Count: {risk_info['pattern_count']}\n")
                f.write(f"   Patterns: {risk_info['patterns']}\n\n")
            
            # Pattern summaries
            f.write("PATTERN DETECTION SUMMARY\n")
            f.write("-" * 40 + "\n")
            
            round_tripping = self.detect_round_tripping()
            layering = self.detect_layering_patterns()
            smurfing = self.detect_smurfing_patterns()
            temporal = self.detect_temporal_patterns()
            geographic = self.detect_geographic_patterns()
            
            f.write(f"Round-Tripping Patterns: {len(round_tripping)}\n")
            f.write(f"Layering Patterns: {len(layering)}\n")
            f.write(f"Smurfing Patterns: {len(smurfing)}\n")
            f.write(f"Temporal Anomalies: {len(temporal)}\n")
            f.write(f"Geographic Anomalies: {len(geographic)}\n\n")
            
            # Investigation recommendations
            f.write("INVESTIGATION RECOMMENDATIONS\n")
            f.write("-" * 40 + "\n")
            
            high_risk_entities = [person for person, risk_info in risk_scores.items() 
                                if risk_info['risk_score'] >= 7]
            
            f.write(f"Priority Investigations ({len(high_risk_entities)} entities):\n")
            for person in high_risk_entities[:5]:
                f.write(f"- {person}\n")
            
            f.write("\nRecommended Actions:\n")
            f.write("1. Freeze accounts of high-risk entities\n")
            f.write("2. Investigate transaction chains for shell companies\n")
            f.write("3. Monitor cross-border transfers to tax havens\n")
            f.write("4. Analyze temporal patterns for rapid movement\n")
            f.write("5. Review network connections for money laundering hubs\n")
        
        print(f"Report saved to {output_file}")
        return output_file
    
    def visualize_network(self, output_file="transaction_network.png"):
        """Visualize the transaction network"""
        print(f"\n=== Generating Network Visualization: {output_file} ===")
        
        if self.transaction_graph is None:
            self.build_transaction_network()
        
        plt.figure(figsize=(15, 10))
        
        # Use spring layout for better visualization
        pos = nx.spring_layout(self.transaction_graph, k=1, iterations=50)
        
        # Draw nodes by type
        person_nodes = [n for n, d in self.transaction_graph.nodes(data=True) if d.get('type') == 'person']
        bank_nodes = [n for n, d in self.transaction_graph.nodes(data=True) if d.get('type') == 'bank']
        country_nodes = [n for n, d in self.transaction_graph.nodes(data=True) if d.get('type') == 'country']
        
        nx.draw_networkx_nodes(self.transaction_graph, pos, nodelist=person_nodes, 
                              node_color='lightblue', node_size=300, label='Persons')
        nx.draw_networkx_nodes(self.transaction_graph, pos, nodelist=bank_nodes, 
                              node_color='lightgreen', node_size=500, label='Banks')
        nx.draw_networkx_nodes(self.transaction_graph, pos, nodelist=country_nodes, 
                              node_color='lightcoral', node_size=200, label='Countries')
        
        # Draw edges
        nx.draw_networkx_edges(self.transaction_graph, pos, alpha=0.3, arrows=True)
        
        plt.title("Transaction Network Analysis", fontsize=16, fontweight='bold')
        plt.legend()
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Network visualization saved to {output_file}")
        return output_file

def main():
    """Main function to run the money laundering detection system"""
    print("🚨 MONEY LAUNDERING PATTERN DETECTION SYSTEM 🚨")
    print("=" * 60)
    
    # Initialize detector
    detector = MoneyLaunderingDetector("Big_Black_Money_Dataset (1).csv")
    
    # Load data
    detector.load_data()
    
    # Run all detection methods
    print("\n🔍 Running Pattern Detection Algorithms...")
    
    # Generate comprehensive report
    report_file = detector.generate_report()
    
    # Generate network visualization
    network_file = detector.visualize_network()
    
    print(f"\n✅ Analysis Complete!")
    print(f"📄 Report: {report_file}")
    print(f"📊 Network: {network_file}")
    
    # Display top 5 high-risk entities
    risk_scores = detector.calculate_risk_scores()
    print(f"\n🚨 TOP 5 HIGH-RISK ENTITIES:")
    print("-" * 40)
    for i, (person, risk_info) in enumerate(list(risk_scores.items())[:5]):
        print(f"{i+1}. {person} - Risk Score: {risk_info['risk_score']:.2f}/10")

if __name__ == "__main__":
    main()
