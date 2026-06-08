import networkx as nx
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

def load_graph(filepath):
    G = nx.read_edgelist(filepath, delimiter=' ', nodetype=int)
    return G

def graph_to_matrix(G):
    return nx.to_scipy_sparse_array(G, dtype=float)

def power_iteration(T, num_iterations=100, tolerance=1e-6):
    k = T.shape[0]
    y = np.random.rand(k)
    y = y / np.linalg.norm(y)
    
    for _ in range(num_iterations):
        y_next = T.dot(y)
        y_next = y_next / np.linalg.norm(y_next)
        if np.linalg.norm(y_next - y) < tolerance:
            y = y_next
            break
        y = y_next
    return y

def custom_lanczos(A, k=15):
    n = A.shape[0]
    k = min(k, n) 
    
    alphas = np.zeros(k)
    betas = np.zeros(k)
    V = np.zeros((n, k))
    
    v = np.random.rand(n)
    v = v / np.linalg.norm(v)
    V[:, 0] = v
    
    v_prev = np.zeros(n)
    beta = 0.0
    
    for j in range(k):
        w = A.dot(V[:, j])
        if j > 0:
            w = w - beta * v_prev
            
        alpha = np.dot(w, V[:, j])
        alphas[j] = alpha
        
        w = w - alpha * V[:, j]
        beta = np.linalg.norm(w)
        
        if beta < 1e-10:
            k = j + 1
            break
            
        if j < k - 1:
            betas[j] = beta
            v_prev = V[:, j]
            V[:, j+1] = w / beta
            
    T = np.diag(alphas[:k]) + np.diag(betas[:k-1], k=1) + np.diag(betas[:k-1], k=-1)
    
    eigenvector_T = power_iteration(T)
    
    eigenvector_A = V[:, :k].dot(eigenvector_T)
    
    centrality_vector = np.abs(eigenvector_A)
    max_val = centrality_vector.max()
    if max_val > 0:
        centrality_vector = centrality_vector / max_val
        
    return centrality_vector

def print_top_hubs(G, centrality_vector, top_n=10):
    nodes = list(G.nodes())
    centrality_dict = dict(zip(nodes, centrality_vector))
    sorted_hubs = sorted(centrality_dict.items(), key=lambda item: item[1], reverse=True)
    
    print(f"\n ТОП-{top_n} найвпливовіших профілів у мережі Facebook:")
    print(f"{'Місце':<7} | {'ID профілю':<15} | {'Спектральна центральність'}")
  
    for rank, (node, score) in enumerate(sorted_hubs[:top_n], start=1):
        print(f"#{rank:<5} | Вузол: {str(node):<10} | {score:.4f}")

def visualize_large_graph(G, centrality_vector):
    print("\nОбчислюємо координати для графіка...")
    plt.figure(figsize=(12, 10))
    plt.title("Спектральна центральність: Мережа Facebook", fontsize=16)

    pos = nx.spring_layout(G, seed=42)

    node_sizes = [score * 500 + 10 for score in centrality_vector]

    nodes = nx.draw_networkx_nodes(
        G, pos, 
        node_size=node_sizes, 
        node_color=centrality_vector, 
        cmap=plt.cm.plasma, 
        alpha=0.8,
        linewidths=0
    )
    
    nx.draw_networkx_edges(G, pos, alpha=0.03, edge_color="gray")

    cbar = plt.colorbar(nodes, ax=plt.gca(), fraction=0.046, pad=0.04)
    cbar.set_label("Рівень впливовості", rotation=270, labelpad=20)

    plt.axis("off")
    plt.tight_layout()
    print("Графік готовий")
    plt.show()

if __name__ == "__main__":
    file_path = "facebook_real.txt"
    my_graph = load_graph(file_path)
    
    print(f"\nСтатистика графа:")
    print(f"Кількість вузлів: {my_graph.number_of_nodes()}")
    print(f"Кількість ребер: {my_graph.number_of_edges()}")

    A_sparse = graph_to_matrix(my_graph)
    
    print("\nОбчислюємо центральність методом Ланцоша...")
    centrality = custom_lanczos(A_sparse, k=20)
    
    print_top_hubs(my_graph, centrality, top_n=10)
    
    visualize_large_graph(my_graph, centrality)