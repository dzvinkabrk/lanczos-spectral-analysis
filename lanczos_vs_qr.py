import numpy as np
import scipy.sparse as sp
import networkx as nx
import matplotlib.pyplot as plt
import time
import numpy as np
import scipy.sparse as sp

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

def lanczos(A, k=10):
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
    
    print(f"\nТОП-{top_n} найвпливовіших вузлів у мережі:")
    print("-" * 45)
    print(f"{'Місце':<7} | {'Назва вузла':<15} | {'Спектральна центральність'}")
    print("-" * 45)
    
    for rank, (node, score) in enumerate(sorted_hubs[:top_n], start=1):
        print(f"#{rank:<5} | Вузол: {str(node):<10} | {score:.4f}")
        
    return sorted_hubs

def visualize_graph(G, centrality_vector):
    plt.figure(figsize=(10, 8))
    plt.title("Оцінка спектральної центральності вузлів", fontsize=16, fontweight='bold', pad=20)

    pos = nx.spring_layout(G, seed=42)
    node_sizes = [score * 1500 + 100 for score in centrality_vector]

    nodes = nx.draw_networkx_nodes(
        G, pos, 
        node_size=node_sizes, 
        node_color=centrality_vector, 
        cmap=plt.cm.plasma, 
        alpha=0.9, 
        edgecolors="black"
    )
    
    nx.draw_networkx_edges(G, pos, alpha=0.4, edge_color="gray")
    nx.draw_networkx_labels(G, pos, font_size=10, font_color="black", font_weight="bold")

    cbar = plt.colorbar(nodes, ax=plt.gca(), fraction=0.046, pad=0.04)
    cbar.set_label("Рівень впливовості (Власний вектор)", rotation=270, labelpad=20)

    plt.axis("off")
    plt.tight_layout()
    plt.show()

print("\n Порівняння алгоритмів на великій розрідженій матриці ")

N = 2000
density = 0.01

A_random = sp.random(N, N, density=density, format='csr', data_rvs=np.random.randn)
# симетричність
A_sparse = A_random + A_random.T 

start_time = time.time()
centrality = lanczos(A_sparse, k=20) 
lanczos_time = time.time() - start_time

print(f"Час виконання методу Ланцоша: {lanczos_time:.5f} секунд")

A_dense = A_sparse.toarray() 

start_time = time.time()
eigenvalues, eigenvectors = np.linalg.eigh(A_dense)
qr_time = time.time() - start_time

print(f"Час виконання класичного методу (eigh): {qr_time:.5f} секунд")

if lanczos_time > 0:
    speedup = qr_time / lanczos_time
    print(f"\n Метод Ланцоша швидший у {speedup:.1f} разів!")

    