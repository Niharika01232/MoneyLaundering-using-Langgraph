import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set up for ultra-high quality plots
plt.style.use('seaborn-v0_8')
plt.rcParams['figure.figsize'] = (30, 24)
plt.rcParams['font.size'] = 14
plt.rcParams['axes.linewidth'] = 2.5

class MegaNetworkAnalyzer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.G = None
        
    def load_data(self):
        print("📊 Loading transaction data...")
        self.df = pd.read_csv(self.data_path)
        self.df['Date of Transaction'] = pd.to_datetime(self.df['Date of Transaction'])
        print(f"✅ Loaded {len(self.df)} transactions")
        
    def build_mega_network(self):
        print("🔗 Building mega transaction network...")
        
        # Create directed graph
        self.G = nx.DiGraph()
        
        # Add nodes with enhanced attributes
        for _, row in self.df.iterrows():
            person = row['Person Involved']
            bank = row['Financial Institution']
            country = row['Country']
            dest_country = row['Destination Country']
            amount = row['Amount (USD)']
            risk_score = row['Money Laundering Risk Score']
            shell_companies = row['Shell Companies Involved']
            industry = row['Industry']
            transaction_type = row['Transaction Type']
            
            # Add nodes with comprehensive attributes
            self.G.add_node(person, 
                           type='person', 
                           risk_score=risk_score,
                           shell_companies=shell_companies,
                           total_amount=amount,
                           industry=industry)
            
            self.G.add_node(bank, 
                           type='bank',
                           risk_score=risk_score,
                           transaction_type=transaction_type)
            
            self.G.add_node(country, 
                           type='country',
                           risk_score=risk_score)
            
            self.G.add_node(dest_country, 
                           type='country',
                           risk_score=risk_score)
            
            # Add edges with detailed transaction info
            self.G.add_edge(person, bank, 
                           amount=amount,
                           risk_score=risk_score,
                           shell_companies=shell_companies,
                           date=row['Date of Transaction'],
                           transaction_type=transaction_type)
            
            self.G.add_edge(bank, dest_country,
                           amount=amount,
                           risk_score=risk_score,
                           shell_companies=shell_companies,
                           date=row['Date of Transaction'],
                           transaction_type=transaction_type)
        
        print(f"✅ Mega network built with {self.G.number_of_nodes()} nodes and {self.G.number_of_edges()} edges")
        return self.G
    
    def create_mega_visualization(self, output_file="mega_transaction_network.png"):
        print(f"🎨 Creating mega network visualization: {output_file}")
        
        # Calculate comprehensive metrics
        degree_cent = nx.degree_centrality(self.G)
        between_cent = nx.betweenness_centrality(self.G)
        close_cent = nx.closeness_centrality(self.G)
        eigen_cent = nx.eigenvector_centrality(self.G, max_iter=1000)
        
        # Calculate risk scores for nodes
        node_risks = {}
        for node in self.G.nodes():
            if self.G.nodes[node].get('type') == 'person':
                person_txs = self.df[self.df['Person Involved'] == node]
                if len(person_txs) > 0:
                    avg_risk = person_txs['Money Laundering Risk Score'].mean()
                    total_amount = person_txs['Amount (USD)'].sum()
                    shell_count = person_txs['Shell Companies Involved'].sum()
                    tx_count = len(person_txs)
                    
                    # Enhanced risk calculation
                    risk_score = min(10, avg_risk + (shell_count * 0.3) + (tx_count * 0.1))
                    node_risks[node] = {
                        'risk_score': risk_score,
                        'total_amount': total_amount,
                        'transaction_count': tx_count,
                        'shell_companies': shell_count,
                        'avg_amount': total_amount / tx_count if tx_count > 0 else 0
                    }
        
        # Create comprehensive visualization
        fig = plt.figure(figsize=(30, 24))
        
        # Create grid layout
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Main Network (top left, spans 2x2)
        ax_main = fig.add_subplot(gs[0:2, 0:2])
        
        print("  📊 Creating main network plot...")
        
        # Use spring layout with better parameters
        pos = nx.spring_layout(self.G, k=3, iterations=150, seed=42)
        
        # Separate nodes by type
        person_nodes = [n for n, d in self.G.nodes(data=True) if d.get('type') == 'person']
        bank_nodes = [n for n, d in self.G.nodes(data=True) if d.get('type') == 'bank']
        country_nodes = [n for n, d in self.G.nodes(data=True) if d.get('type') == 'country']
        
        # Enhanced node sizes based on multiple factors
        person_sizes = []
        person_colors = []
        for n in person_nodes:
            if n in node_risks:
                risk = node_risks[n]['risk_score']
                amount = node_risks[n]['total_amount']
                # Size based on amount and centrality
                size = (amount / 1000000) * 100 + degree_cent.get(n, 0) * 10000
                person_sizes.append(max(50, min(1000, size)))
                
                # Color based on risk
                if risk >= 9:
                    person_colors.append('darkred')
                elif risk >= 7:
                    person_colors.append('red')
                elif risk >= 5:
                    person_colors.append('orange')
                elif risk >= 3:
                    person_colors.append('yellow')
                else:
                    person_colors.append('lightblue')
            else:
                person_sizes.append(50)
                person_colors.append('lightgray')
        
        bank_sizes = [degree_cent.get(n, 0) * 15000 + 200 for n in bank_nodes]
        country_sizes = [degree_cent.get(n, 0) * 8000 + 100 for n in country_nodes]
        
        # Draw nodes with enhanced styling
        nx.draw_networkx_nodes(self.G, pos, nodelist=person_nodes, 
                              node_color=person_colors, node_size=person_sizes, 
                              alpha=0.8, ax=ax_main, label='Persons')
        
        nx.draw_networkx_nodes(self.G, pos, nodelist=bank_nodes, 
                              node_color='lightgreen', node_size=bank_sizes, 
                              alpha=0.7, ax=ax_main, label='Banks')
        
        nx.draw_networkx_nodes(self.G, pos, nodelist=country_nodes, 
                              node_color='lightcoral', node_size=country_sizes, 
                              alpha=0.6, ax=ax_main, label='Countries')
        
        # Draw edges with amount-based width
        edge_weights = [self.G[u][v]['amount'] / 1000000 for u, v in self.G.edges()]
        nx.draw_networkx_edges(self.G, pos, alpha=0.3, arrows=True, 
                              edge_color='gray', width=edge_weights, ax=ax_main)
        
        ax_main.set_title("MEGA TRANSACTION NETWORK ANALYSIS", fontsize=24, fontweight='bold', pad=30)
        ax_main.legend(fontsize=16, loc='upper right')
        ax_main.axis('off')
        
        # 2. Risk Distribution (top right)
        ax_risk = fig.add_subplot(gs[0, 2])
        print("  📈 Creating risk distribution plot...")
        
        risk_scores = [info['risk_score'] for info in node_risks.values()]
        ax_risk.hist(risk_scores, bins=25, color='skyblue', alpha=0.7, edgecolor='black')
        ax_risk.set_xlabel('Risk Score', fontsize=16)
        ax_risk.set_ylabel('Number of Entities', fontsize=16)
        ax_risk.set_title('Risk Score Distribution', fontsize=18, fontweight='bold')
        ax_risk.grid(True, alpha=0.3)
        
        mean_risk = np.mean(risk_scores)
        ax_risk.axvline(mean_risk, color='red', linestyle='--', linewidth=3, 
                       label=f'Mean: {mean_risk:.2f}')
        ax_risk.legend(fontsize=14)
        
        # 3. Top High-Risk Entities (middle right)
        ax_entities = fig.add_subplot(gs[1, 2])
        print("  🚨 Creating high-risk entities plot...")
        
        sorted_risks = sorted(node_risks.items(), key=lambda x: x[1]['risk_score'], reverse=True)[:12]
        entities = [item[0] for item in sorted_risks]
        risks = [item[1]['risk_score'] for item in sorted_risks]
        
        colors = ['darkred' if r >= 9 else 'red' if r >= 7 else 'orange' if r >= 5 else 'yellow' for r in risks]
        
        bars = ax_entities.barh(entities, risks, color=colors, alpha=0.8)
        ax_entities.set_xlabel('Risk Score', fontsize=16)
        ax_entities.set_title('Top 12 High-Risk Entities', fontsize=18, fontweight='bold')
        ax_entities.grid(True, alpha=0.3)
        
        for bar, risk in zip(bars, risks):
            ax_entities.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, 
                           f'{risk:.1f}', ha='left', va='center', fontweight='bold', fontsize=12)
        
        # 4. Amount vs Risk Scatter (bottom left)
        ax_scatter = fig.add_subplot(gs[2, 0])
        print("  💰 Creating amount vs risk scatter plot...")
        
        amounts = [info['total_amount'] for info in node_risks.values()]
        risk_scores_scatter = [info['risk_score'] for info in node_risks.values()]
        
        scatter = ax_scatter.scatter(amounts, risk_scores_scatter, 
                                   c=risk_scores_scatter, cmap='RdYlBu_r', 
                                   alpha=0.6, s=100)
        
        ax_scatter.set_xlabel('Total Amount (USD)', fontsize=16)
        ax_scatter.set_ylabel('Risk Score', fontsize=16)
        ax_scatter.set_title('Amount vs Risk Score', fontsize=18, fontweight='bold')
        ax_scatter.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax_scatter)
        cbar.set_label('Risk Score', fontsize=14)
        
        # 5. Transaction Count vs Shell Companies (bottom middle)
        ax_shell = fig.add_subplot(gs[2, 1])
        print("  🏢 Creating shell company analysis...")
        
        tx_counts = [info['transaction_count'] for info in node_risks.values()]
        shell_counts = [info['shell_companies'] for info in node_risks.values()]
        
        scatter_shell = ax_shell.scatter(tx_counts, shell_counts, 
                                       c=risk_scores_scatter, cmap='RdYlBu_r', 
                                       alpha=0.6, s=100)
        
        ax_shell.set_xlabel('Number of Transactions', fontsize=16)
        ax_shell.set_ylabel('Shell Companies Involved', fontsize=16)
        ax_shell.set_title('Transactions vs Shell Companies', fontsize=18, fontweight='bold')
        ax_shell.grid(True, alpha=0.3)
        
        # 6. Network Centrality Analysis (bottom right)
        ax_centrality = fig.add_subplot(gs[2, 2])
        print("  🔗 Creating centrality analysis...")
        
        # Get top centrality nodes
        top_degree = sorted(degree_cent.items(), key=lambda x: x[1], reverse=True)[:10]
        nodes = [item[0] for item in top_degree]
        centrality_values = [item[1] for item in top_degree]
        
        bars_cent = ax_centrality.bar(range(len(nodes)), centrality_values, 
                                     color='lightgreen', alpha=0.8)
        ax_centrality.set_xlabel('Top Network Nodes', fontsize=16)
        ax_centrality.set_ylabel('Degree Centrality', fontsize=16)
        ax_centrality.set_title('Top 10 Network Hubs', fontsize=18, fontweight='bold')
        ax_centrality.set_xticks(range(len(nodes)))
        ax_centrality.set_xticklabels([n[:15] + '...' if len(n) > 15 else n for n in nodes], 
                                     rotation=45, ha='right')
        ax_centrality.grid(True, alpha=0.3)
        
        # Add statistics text
        fig.text(0.02, 0.02, f'Network Statistics: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges\n'
                f'High-Risk Entities: {len([r for r in risk_scores if r >= 7])}\n'
                f'Total Money Involved: ${sum(amounts):,.0f}', 
                fontsize=14, bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
        
        # Save with ultra-high DPI
        plt.savefig(output_file, dpi=400, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        plt.close()
        
        print(f"  ✅ Mega network visualization saved to {output_file}")
        return output_file

def main():
    print("🚨 MEGA TRANSACTION NETWORK ANALYZER 🚨")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = MegaNetworkAnalyzer("Big_Black_Money_Dataset (1).csv")
    
    # Load data
    analyzer.load_data()
    
    # Build network
    analyzer.build_mega_network()
    
    # Create mega visualization
    mega_file = analyzer.create_mega_visualization()
    
    print(f"\n✅ Mega Network Analysis Complete!")
    print(f"📊 Mega Network Visualization: {mega_file}")
    
    # Display statistics
    G = analyzer.G
    print(f"\n📈 MEGA NETWORK STATISTICS:")
    print(f"- Total Nodes: {G.number_of_nodes()}")
    print(f"- Total Edges: {G.number_of_edges()}")
    print(f"- Person Nodes: {len([n for n, d in G.nodes(data=True) if d.get('type') == 'person'])}")
    print(f"- Bank Nodes: {len([n for n, d in G.nodes(data=True) if d.get('type') == 'bank'])}")
    print(f"- Country Nodes: {len([n for n, d in G.nodes(data=True) if d.get('type') == 'country'])}")

if __name__ == "__main__":
    main()
