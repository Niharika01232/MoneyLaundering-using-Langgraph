import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set up for high-quality plots
plt.style.use('seaborn-v0_8')
plt.rcParams['figure.figsize'] = (20, 16)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 2

class EnhancedNetworkVisualizer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.G = None
        
    def load_data(self):
        print("📊 Loading transaction data...")
        self.df = pd.read_csv(self.data_path)
        self.df['Date of Transaction'] = pd.to_datetime(self.df['Date of Transaction'])
        print(f"✅ Loaded {len(self.df)} transactions")
        
    def build_enhanced_network(self):
        print("🔗 Building enhanced transaction network...")
        
        # Create directed graph
        self.G = nx.DiGraph()
        
        # Add nodes with attributes
        for _, row in self.df.iterrows():
            person = row['Person Involved']
            bank = row['Financial Institution']
            country = row['Country']
            dest_country = row['Destination Country']
            amount = row['Amount (USD)']
            risk_score = row['Money Laundering Risk Score']
            shell_companies = row['Shell Companies Involved']
            
            # Add nodes with rich attributes
            self.G.add_node(person, 
                           type='person', 
                           risk_score=risk_score,
                           shell_companies=shell_companies,
                           total_amount=amount)
            
            self.G.add_node(bank, 
                           type='bank',
                           risk_score=risk_score)
            
            self.G.add_node(country, 
                           type='country',
                           risk_score=risk_score)
            
            self.G.add_node(dest_country, 
                           type='country',
                           risk_score=risk_score)
            
            # Add edges with transaction details
            self.G.add_edge(person, bank, 
                           amount=amount,
                           risk_score=risk_score,
                           shell_companies=shell_companies,
                           date=row['Date of Transaction'])
            
            self.G.add_edge(bank, dest_country,
                           amount=amount,
                           risk_score=risk_score,
                           shell_companies=shell_companies,
                           date=row['Date of Transaction'])
        
        print(f"✅ Network built with {self.G.number_of_nodes()} nodes and {self.G.number_of_edges()} edges")
        return self.G
    
    def calculate_network_metrics(self):
        print("📈 Calculating network metrics...")
        
        # Calculate centrality measures
        degree_centrality = nx.degree_centrality(self.G)
        betweenness_centrality = nx.betweenness_centrality(self.G)
        closeness_centrality = nx.closeness_centrality(self.G)
        
        # Calculate risk scores for nodes
        node_risks = {}
        for node in self.G.nodes():
            if self.G.nodes[node].get('type') == 'person':
                # Get all transactions for this person
                person_txs = self.df[self.df['Person Involved'] == node]
                if len(person_txs) > 0:
                    avg_risk = person_txs['Money Laundering Risk Score'].mean()
                    total_amount = person_txs['Amount (USD)'].sum()
                    shell_count = person_txs['Shell Companies Involved'].sum()
                    
                    # Enhanced risk calculation
                    risk_score = min(10, avg_risk + (shell_count * 0.5) + (len(person_txs) * 0.2))
                    node_risks[node] = {
                        'risk_score': risk_score,
                        'total_amount': total_amount,
                        'transaction_count': len(person_txs),
                        'shell_companies': shell_count
                    }
        
        return degree_centrality, betweenness_centrality, closeness_centrality, node_risks
    
    def create_enhanced_visualization(self, output_file="enhanced_transaction_network.png"):
        print(f"🎨 Creating enhanced network visualization: {output_file}")
        
        # Calculate metrics
        degree_cent, between_cent, close_cent, node_risks = self.calculate_network_metrics()
        
        # Create figure with subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(24, 20))
        
        # 1. Main Network Visualization
        print("  📊 Creating main network plot...")
        
        # Use spring layout for better visualization
        pos = nx.spring_layout(self.G, k=2, iterations=100, seed=42)
        
        # Separate nodes by type
        person_nodes = [n for n, d in self.G.nodes(data=True) if d.get('type') == 'person']
        bank_nodes = [n for n, d in self.G.nodes(data=True) if d.get('type') == 'bank']
        country_nodes = [n for n, d in self.G.nodes(data=True) if d.get('type') == 'country']
        
        # Node sizes based on centrality
        person_sizes = [degree_cent.get(n, 0) * 5000 + 100 for n in person_nodes]
        bank_sizes = [degree_cent.get(n, 0) * 8000 + 200 for n in bank_nodes]
        country_sizes = [degree_cent.get(n, 0) * 3000 + 50 for n in country_nodes]
        
        # Node colors based on risk
        person_colors = []
        for n in person_nodes:
            if n in node_risks:
                risk = node_risks[n]['risk_score']
                if risk >= 8:
                    person_colors.append('red')
                elif risk >= 6:
                    person_colors.append('orange')
                elif risk >= 4:
                    person_colors.append('yellow')
                else:
                    person_colors.append('lightblue')
            else:
                person_colors.append('lightgray')
        
        # Draw nodes
        nx.draw_networkx_nodes(self.G, pos, nodelist=person_nodes, 
                              node_color=person_colors, node_size=person_sizes, 
                              alpha=0.8, ax=ax1, label='Persons')
        
        nx.draw_networkx_nodes(self.G, pos, nodelist=bank_nodes, 
                              node_color='lightgreen', node_size=bank_sizes, 
                              alpha=0.7, ax=ax1, label='Banks')
        
        nx.draw_networkx_nodes(self.G, pos, nodelist=country_nodes, 
                              node_color='lightcoral', node_size=country_sizes, 
                              alpha=0.6, ax=ax1, label='Countries')
        
        # Draw edges with transparency
        nx.draw_networkx_edges(self.G, pos, alpha=0.2, arrows=True, 
                              edge_color='gray', width=0.5, ax=ax1)
        
        ax1.set_title("Enhanced Transaction Network Analysis", fontsize=20, fontweight='bold', pad=20)
        ax1.legend(fontsize=12, loc='upper right')
        ax1.axis('off')
        
        # 2. Risk Score Distribution
        print("  📈 Creating risk distribution plot...")
        
        risk_scores = [info['risk_score'] for info in node_risks.values()]
        ax2.hist(risk_scores, bins=20, color='skyblue', alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Risk Score', fontsize=14)
        ax2.set_ylabel('Number of Entities', fontsize=14)
        ax2.set_title('Risk Score Distribution', fontsize=16, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Add statistics
        mean_risk = np.mean(risk_scores)
        ax2.axvline(mean_risk, color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {mean_risk:.2f}')
        ax2.legend()
        
        # 3. Top High-Risk Entities
        print("  🚨 Creating high-risk entities plot...")
        
        # Get top 15 high-risk entities
        sorted_risks = sorted(node_risks.items(), key=lambda x: x[1]['risk_score'], reverse=True)[:15]
        entities = [item[0] for item in sorted_risks]
        risks = [item[1]['risk_score'] for item in sorted_risks]
        
        colors = ['red' if r >= 8 else 'orange' if r >= 6 else 'yellow' for r in risks]
        
        bars = ax3.barh(entities, risks, color=colors, alpha=0.8)
        ax3.set_xlabel('Risk Score', fontsize=14)
        ax3.set_title('Top 15 High-Risk Entities', fontsize=16, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, risk in zip(bars, risks):
            ax3.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, 
                    f'{risk:.1f}', ha='left', va='center', fontweight='bold')
        
        # 4. Transaction Amount Analysis
        print("  💰 Creating amount analysis plot...")
        
        amounts = [info['total_amount'] for info in node_risks.values()]
        transaction_counts = [info['transaction_count'] for info in node_risks.values()]
        
        # Scatter plot of amount vs transaction count
        scatter = ax4.scatter(transaction_counts, amounts, 
                            c=risk_scores, cmap='RdYlBu_r', 
                            alpha=0.6, s=50)
        
        ax4.set_xlabel('Number of Transactions', fontsize=14)
        ax4.set_ylabel('Total Amount (USD)', fontsize=14)
        ax4.set_title('Transaction Amount vs Count (colored by risk)', fontsize=16, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax4)
        cbar.set_label('Risk Score', fontsize=12)
        
        # Adjust layout
        plt.tight_layout(pad=3.0)
        
        # Save with high DPI
        plt.savefig(output_file, dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        plt.close()
        
        print(f"  ✅ Enhanced network visualization saved to {output_file}")
        return output_file
    
    def create_detailed_network_report(self, output_file="detailed_network_report.txt"):
        print(f"📋 Creating detailed network report: {output_file}")
        
        degree_cent, between_cent, close_cent, node_risks = self.calculate_network_metrics()
        
        with open(output_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("ENHANCED TRANSACTION NETWORK ANALYSIS REPORT\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Network Statistics:\n")
            f.write(f"- Total Nodes: {self.G.number_of_nodes()}\n")
            f.write(f"- Total Edges: {self.G.number_of_edges()}\n")
            f.write(f"- Person Nodes: {len([n for n, d in self.G.nodes(data=True) if d.get('type') == 'person'])}\n")
            f.write(f"- Bank Nodes: {len([n for n, d in self.G.nodes(data=True) if d.get('type') == 'bank'])}\n")
            f.write(f"- Country Nodes: {len([n for n, d in self.G.nodes(data=True) if d.get('type') == 'country'])}\n\n")
            
            # Top high-risk entities
            f.write("TOP 20 HIGH-RISK ENTITIES:\n")
            f.write("-" * 50 + "\n")
            sorted_risks = sorted(node_risks.items(), key=lambda x: x[1]['risk_score'], reverse=True)[:20]
            
            for i, (entity, info) in enumerate(sorted_risks, 1):
                f.write(f"{i:2d}. {entity}\n")
                f.write(f"    Risk Score: {info['risk_score']:.2f}/10\n")
                f.write(f"    Total Amount: ${info['total_amount']:,.2f}\n")
                f.write(f"    Transactions: {info['transaction_count']}\n")
                f.write(f"    Shell Companies: {info['shell_companies']}\n\n")
            
            # Network hubs
            f.write("NETWORK HUBS (High Centrality):\n")
            f.write("-" * 50 + "\n")
            top_degree = sorted(degree_cent.items(), key=lambda x: x[1], reverse=True)[:10]
            
            for i, (node, centrality) in enumerate(top_degree, 1):
                node_type = self.G.nodes[node].get('type', 'unknown')
                f.write(f"{i:2d}. {node} ({node_type}) - Centrality: {centrality:.4f}\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("INVESTIGATION RECOMMENDATIONS:\n")
            f.write("=" * 80 + "\n")
            f.write("1. Focus on entities with risk scores >= 8.0\n")
            f.write("2. Investigate network hubs with high centrality\n")
            f.write("3. Monitor transactions involving multiple shell companies\n")
            f.write("4. Analyze cross-border transaction patterns\n")
            f.write("5. Review high-value transaction chains\n")
        
        print(f"  ✅ Detailed network report saved to {output_file}")
        return output_file

def main():
    print("🚨 ENHANCED TRANSACTION NETWORK VISUALIZER 🚨")
    print("=" * 60)
    
    # Initialize visualizer
    visualizer = EnhancedNetworkVisualizer("Big_Black_Money_Dataset (1).csv")
    
    # Load data
    visualizer.load_data()
    
    # Build network
    visualizer.build_enhanced_network()
    
    # Create enhanced visualization
    network_file = visualizer.create_enhanced_visualization()
    
    # Create detailed report
    report_file = visualizer.create_detailed_network_report()
    
    print(f"\n✅ Enhanced Network Analysis Complete!")
    print(f"📊 Network Visualization: {network_file}")
    print(f"📋 Detailed Report: {report_file}")
    
    # Display network statistics
    G = visualizer.G
    print(f"\n📈 NETWORK STATISTICS:")
    print(f"- Total Nodes: {G.number_of_nodes()}")
    print(f"- Total Edges: {G.number_of_edges()}")
    print(f"- Person Nodes: {len([n for n, d in G.nodes(data=True) if d.get('type') == 'person'])}")
    print(f"- Bank Nodes: {len([n for n, d in G.nodes(data=True) if d.get('type') == 'bank'])}")
    print(f"- Country Nodes: {len([n for n, d in G.nodes(data=True) if d.get('type') == 'country'])}")

if __name__ == "__main__":
    main()
