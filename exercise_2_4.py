import numpy as np
from Assignment4 import forward_pass, backward_pass,softmax, initialize_RNN, read_data, one_hot
from torch_gradient_computations_column_wise import ComputeGradsWithTorch
import time




def forward_pass_fast(RNN, X, Y, h0):
    U = RNN['U']
    W = RNN['W']
    V = RNN['V']
    b = RNN['b']
    c = RNN['c']

    K, seq_length = X.shape
    m = h0.shape[0]

    A = np.zeros((m, seq_length))
    H = np.zeros((m, seq_length))
    O = np.zeros((K, seq_length))
    P = np.zeros((K, seq_length))
    char_indices = np.argmax(X, axis=0)
    UX_precomputed = U[:, char_indices]
    h = h0
    loss = 0
    for t in range(seq_length):
        ux_t = UX_precomputed[:, t].reshape(m, 1)
        a_t = np.dot(W, h) + ux_t + b
        h = np.tanh(a_t)
        o_t = np.dot(V, h) + c
        p_t = softmax(o_t)
        
        A[:, t] = a_t.flatten()
        H[:, t] = h.flatten()
        O[:, t] = o_t.flatten()
        P[:, t] = p_t.flatten()
        y_t = Y[:, t].reshape(K, 1)
        # cross-entropy loss
        loss += -np.log(np.dot(y_t.T, p_t))[0, 0]
    loss = loss / seq_length
    cache = {
        'A': A,
        'H': H,
        'O': O,
        'P': P,
        'X': X,
        'Y': Y,
        'h0': h0,
        'char_indices': char_indices
    }
    return loss, cache


def backward_pass_fast(RNN, cache):
    U = RNN['U']
    W = RNN['W']
    V = RNN['V']
    A = cache['A']
    H = cache['H']
    P = cache['P']
    X = cache['X']
    Y = cache['Y']
    h0 = cache['h0']
    char_indices = cache['char_indices']

    K, seq_length = X.shape
    m = h0.shape[0]
    grads = {}
    grads['W'] = np.zeros_like(W)
    grads['b'] = np.zeros((m, 1))
    G = P - Y
    grads['V'] = np.dot(G, H.T)
    grads['c'] = np.sum(G, axis=1, keepdims=True)
    grads['U'] = np.zeros_like(U)
    dh_next = np.zeros((m, 1))

    for t in reversed(range(seq_length)):
        a_t = A[:, t].reshape(m, 1)
        g_t = G[:, t].reshape(K, 1)

        if t == 0:
            h_prev = h0
        else:
            h_prev = H[:, t - 1].reshape(m, 1)

        dh = np.dot(V.T, g_t) + dh_next
        da = dh * (1 - np.tanh(a_t)**2)
        idx = char_indices[t]
        grads['U'][:, idx] += da.flatten()
        grads['W'] += np.outer(da.flatten(), h_prev.flatten())
        grads['b'] += da
        
        dh_next = np.dot(W.T, da)
    
    for kk in grads:
        grads[kk] /= seq_length
  
    for kk in grads:
        grads[kk] = np.clip(grads[kk], -5, 5)
    return grads


def main():
    book_dir = "./"
    book_data, _, char_to_ind, _, k = read_data(book_dir)
    m = 100
    seq_lenght = 25
    RNN, _= initialize_RNN(k, m = m, eta = 0.001, seq_length=seq_lenght)
    x_char = book_data[:seq_lenght]
    Y_char = book_data[1:seq_lenght + 1]
    X = one_hot(x_char, char_to_ind, k)
    Y = one_hot(Y_char, char_to_ind, k)
    h0 = np.zeros((m, 1))
    y_inices = np.array([char_to_ind[ch] for ch in Y_char])


    # original
    start = time.time()
    _, cache = forward_pass(RNN, X, Y, h0)
    grads = backward_pass(RNN, cache)
    end = time.time()
    times = end - start
    print(f"\nOrginal Gradient Computation = {times} sec")
    print("**********************************************")

    # fast 
    start_fast = time.time()
    _, cache_fast = forward_pass_fast(RNN, X, Y, h0)
    grads_fast = backward_pass_fast(RNN, cache_fast)
    end_fast = time.time()
    fast_time = end_fast - start_fast
    print(f"\n Fast Gradient Computation = {fast_time} sec")
    print("**********************************************")

    print(f"\n Compare Speed up of fast GC to original GC = "
          f"{times / fast_time:.5f}X")
    print("**********************************************")

    # gradien check with original and fast
    print("\n Gradient Check Original vs Fast")
    for key in grads:
        difference_1 = np.mean(np.abs(grads[key] - grads_fast[key]))
        print(f"{key}: mean absolute difference = {difference_1}")


    # PyTorch 
    print("**********************************************")
    star_py = time.time()
    torch_grads = ComputeGradsWithTorch(X, y_inices, h0, RNN)
    end_py = time.time()
    torch_time = end_py - star_py
    print(f"\n PyTorch Gradient Computation {torch_time} sec")
    print("**********************************************")


    print("\n Gradient check Fast vs PyTorch:")
    for key in grads:
        difference_2 = np.mean(np.abs(grads_fast[key] - torch_grads[key]))
        print(f"{key}: mean absolute difference = {difference_2}")
    
    print("**********************************************")
    print(f"compare the speed up of fast GC to pytorch GC = "
          f"{torch_time / fast_time:.5f} x")



if __name__ == '__main__':
    main()