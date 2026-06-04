
import numpy as np
from Assignment4 import trainRNN,softmax, initializeAdam, one_hot, forward_pass, backward_pass, adamUpdate, synthesize_text, onehotToText, read_data, initialize_RNN
import copy
import matplotlib.pyplot as plt


# exercise 2
# train with sequences from random locations in the text at each update iteration.

rng = np.random.default_rng(42)

# 2.1
def trainRNN_random(book_data, char_to_ind, ind_to_char, RNN, hyper_parameters, n_epochs):
    k = len(char_to_ind)
    m = hyper_parameters['m']
    eta = hyper_parameters['eta']
    seq_length = hyper_parameters['seq_length']
    adam = initializeAdam(RNN)

    iteration = 1
    smooth_loss = None
    maxUpdates = (n_epochs * len(book_data)) // seq_length
    smooth_losses = []
    iterations = []
    best_loss = float('inf')
    best_RNN = {}

    for key in RNN:
        best_RNN[key] = RNN[key].copy()

    while iteration <= maxUpdates:
        e = rng.integers(0, len(book_data) - seq_length - 1)
        hprev = np.zeros((m, 1))
        X_chars = book_data[e:e + seq_length]
        Y_chars = book_data[e + 1:e + seq_length + 1]
        X = one_hot(X_chars, char_to_ind, k)
        Y = one_hot(Y_chars, char_to_ind, k)
        loss, cache = forward_pass(RNN, X, Y, hprev)
        grads = backward_pass(RNN, cache)
        RNN, adam = adamUpdate(RNN, grads, adam, iteration, eta)

        if smooth_loss is None:
            smooth_loss = loss
        else:
            smooth_loss = (0.999 * smooth_loss + 0.001 * loss)
        
        smooth_losses.append(smooth_loss)
        iterations.append(iteration)

        if smooth_loss < best_loss:
            best_loss = smooth_loss
            for key in RNN:
                best_RNN[key] = RNN[key].copy()

        if iteration == 1 or iteration % 10000 == 0:
            print(f"iter = {iteration}, smooth_loss = {smooth_loss}")
            print("\n###########################")
            Y_generated = synthesize_text(RNN, hprev, X[:, 0:1], 200)
            generated_text = onehotToText(Y_generated, ind_to_char)
            print(generated_text)
            print("#############################\n")

        iteration += 1
    return best_RNN, smooth_losses, iterations


#   2.2 
def trainRNN_batch_size(book_data, char_to_ind, ind_to_char, RNN, hyper_parameters, n_epochs, batch_size):
    k = len(char_to_ind)
    m = hyper_parameters['m']
    eta = hyper_parameters['eta']
    seq_length = hyper_parameters['seq_length']
    adam = initializeAdam(RNN)
    iteration = 1
    smooth_loss = None
    smooth_losses = []
    iterations = []
    best_loss = float('inf')
    best_RNN = {}
    
    for key in RNN:
        best_RNN[key] = RNN[key].copy()
    maxUpdates = (n_epochs * len(book_data)) // (seq_length * batch_size)
    while iteration <= maxUpdates:
        batch_grads = {}
        for key in RNN:
            batch_grads[key] = np.zeros_like(RNN[key])
        
        batch_loss = 0
        # batch size
        for _ in range(batch_size):
            e = rng.integers(0, len(book_data) - seq_length - 1)
            X_char = book_data[e:e + seq_length]
            Y_char = book_data[e + 1:e + seq_length + 1]
            X = one_hot(X_char, char_to_ind, k)
            Y = one_hot(Y_char, char_to_ind, k)
            hprev = np.zeros((m, 1))
            loss, cache = forward_pass(RNN, X, Y, hprev)
            grads = backward_pass(RNN, cache)
            for key in grads:
                batch_grads[key] += grads[key]
            batch_loss += loss

        for key in batch_grads:
            batch_grads[key] /= batch_size

        # avarega batch size loss
        batch_loss /= batch_size
        RNN, adam = adamUpdate(RNN, batch_grads, adam, iteration, eta)

        if smooth_loss is None:
            smooth_loss = batch_loss
        else:
            smooth_loss = (0.999 * smooth_loss + 0.001 * batch_loss)

        smooth_losses.append(smooth_loss)
        iterations.append(iteration)

        if smooth_loss < best_loss:
            best_loss = smooth_loss
            for key in RNN:
                best_RNN[key] = RNN[key].copy()

        if iteration == 1 or iteration % 10000 == 0:
            print(f"iter = {iteration}, smooth_loss = {smooth_loss}")
            print("\n###########################")
            x0 = X[:, 0:1]
            Y_generated = synthesize_text(RNN, hprev, x0, 200)
            generated_text = onehotToText(Y_generated, ind_to_char)
            print(generated_text)
            print("###########################\n")
        
        iteration += 1
    return best_RNN, smooth_losses, iterations


#ex 2.3
def temperature_sampling(RNN, h0, x0, n, T):
    U = RNN['U']
    W = RNN['W']
    V = RNN['V']
    b = RNN['b']
    c = RNN['c']
    k = x0.shape[0]
    Y = np.zeros((k, n))
    h = h0
    x = x0

    for t in range(n):
        a = W @ h + U @ x + b
        h = np.tanh(a)
        o = V @ h + c
        p = softmax(o / T)
        cp = np.cumsum(p, axis=0)
        r = rng.uniform()
        ii = np.argmax(cp > r)
        x = np.zeros((k, 1))
        x[ii] = 1
        Y[:, t] = x.flatten()

    return Y






# ex 2.3
def nucleus_sampling(RNN, h0, x0, n, theta):
    U = RNN['U']
    W = RNN['W']
    V = RNN['V']
    b = RNN['b']
    c = RNN['c']
    k = x0.shape[0]
    Y = np.zeros((k, n))
    h = h0
    x = x0

    for t in range(n):
        a = W @ h + U @ x + b
        h = np.tanh(a)
        o = V @ h + c
        p = softmax(o).flatten()
        sorted_idx = np.argsort(p)[::-1]
        sorted_p = p[sorted_idx]
        cumulative = np.cumsum(sorted_p)
        k_t = np.searchsorted(cumulative, theta) + 1
        nucleus_idx = sorted_idx[:k_t]
        nucleus_p = p[nucleus_idx]
        nucleus_p /= np.sum(nucleus_p)

        ii = rng.choice(nucleus_idx, p=nucleus_p)
        x = np.zeros((k, 1))
        x[ii] = 1
        Y[:, t] = x.flatten()
    return Y


def plotboth(iterations_rand, smooth_rand, iterations_batch, smooth_batch, batch_size):
    plt.figure(figsize=(10, 6))
    plt.plot(iterations_rand, smooth_rand, label='Batch Size = 1 (Random)', color='blue', alpha=0.8)
    plt.plot(iterations_batch, smooth_batch, label=f'Batch Size = {batch_size} (more)', color='red', alpha=0.8)
    plt.xlabel('Update steps (Iteration)')
    plt.ylabel('Smooth Loss')
    plt.title(' Smooth loos with random and batch_size')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()




def main():
    book_dir = "./"
    book_data, _, char_to_ind, ind_to_char, k = read_data(book_dir)
    m = 100
    seq_lenght = 25

    RNN, hyper_parameters = initialize_RNN(k, m = m, eta = 0.001, seq_length=seq_lenght)

    # Ex 2.1
    """trained_RNN_rand, smooth_rand, iterations_rand = trainRNN_random(
        book_data,
        char_to_ind,
        ind_to_char,
        RNN,
        hyper_parameters,
        n_epochs= 1
    )
    print("**********    batch_size   *************")
    # Ex 2.2
    batch_size = 4
    trained_RNN_batch, smooth_batch, iterations_batch = trainRNN_batch_size(
        book_data, 
        char_to_ind,
        ind_to_char,
        RNN,
        hyper_parameters,
        n_epochs= 4,
        batch_size=batch_size
    )
    # A passage of length 1000 characters synthesized for best model
    h0 = np.zeros((m, 1))
    x0 = np.zeros((k, 1))
    x0[0] = 1
    Y_final = synthesize_text(trained_RNN_batch, h0, x0, 1000)
    final_text = onehotToText(Y_final, ind_to_char)
    print(f"1000 characters synthesized from my best model\n {final_text}")
    plt.plot(iterations_batch, smooth_batch, color='blue')
    plt.xlabel("Update step (iteration)")
    plt.ylabel("Smooth loss")
    plt.title(f"Smooth Loss with Batch_size={batch_size}")
    plt.show()
    plotboth(iterations_rand, smooth_rand, iterations_batch, smooth_batch, batch_size)"""


    #ex 2.3
    h0 = np.zeros((m, 1))
    x0 = np.zeros((k, 1))
    x0[0] = 1
    trained_RNN, _, _ = trainRNN(
        book_data,
        char_to_ind,
        ind_to_char,
        RNN,
        hyper_parameters,
        n_epochs = 2.3
    )
    # Temperature Sampling
    """T = 0.1
    Y = temperature_sampling(trained_RNN, h0, x0, 1000, T=T)
    print(f"\n Temperature parameter T = {T}")
    result_T = onehotToText(Y, ind_to_char)
    print(result_T)"""

    #Nucleus Sampling
    theta = 0.99
    Y = nucleus_sampling(trained_RNN, h0, x0, 1000, theta=theta)
    print(f"\n Nucleus Sampling θ = {theta}")
    result_N = onehotToText(Y, ind_to_char)
    print(result_N)



if __name__ == '__main__':
    main()


    
