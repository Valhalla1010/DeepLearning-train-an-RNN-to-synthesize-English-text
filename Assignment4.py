import numpy as np
from torch_gradient_computations_column_wise import *
import matplotlib.pyplot as plt

#EX_1: 0.1 Read in the data
def read_data(book_dir):
    book_fname = book_dir + 'goblet_book.txt'
    fid = open(book_fname, 'r')
    book_data = fid.read() # full text data
    # To get a vector containing the unique characters in book_data(list if char)
    unique_chars = sorted(list(set(book_data)))
    # K corresponds to the dimonesionality of the output and input vector of RNN 
    k = len(unique_chars)
    chat_to_ind = {} 
    ind_to_char = {}

    for i, char in enumerate(unique_chars):
        chat_to_ind[char] = i
        ind_to_char[i] = char

    fid.close()

    return book_data, unique_chars, chat_to_ind, ind_to_char, k


# 0.2 Set hyper-parameters & initialize the RNN’s parameters
def initialize_RNN(K, m, eta, seq_length):
    rng = np.random.default_rng(42)
    # hyper parameters
    hyper_parameters = {
        'm': m,
        'eta': eta,
        'seq_length': seq_length
    } 

    # initialize RNN parameters
    RNN = {}
    # bias vectors
    RNN['b'] = np.zeros((m, 1))   # length (m x 1)
    RNN['c'] = np.zeros((K, 1))   # length (k x 1)

    # weight matrices
    RNN['U'] = (1 / np.sqrt(2 * K)) * rng.standard_normal(size = (m, K))
    RNN['W'] = (1 / np.sqrt(2 * m)) * rng.standard_normal(size = (m, m))
    RNN['V'] = (1 / np.sqrt(m)) * rng.standard_normal(size = (K, m))

    return RNN, hyper_parameters

# 0.3 Synthesize text from your randomly initialized RNN
# equation 4
def softmax(x):
    exp_x = np.exp(x - np.max(x))
    p = exp_x / np.sum(exp_x, axis=0)
    return p
# synthesize a sequence of characters using the current parameter values in my RNN.
def synthesize_text(RNN, h0, x0, n):
    rng = np.random.default_rng(42)
    U = RNN['U']
    W = RNN['W']
    V = RNN['V']
    b = RNN['b']
    c = RNN['c']
    K = x0.shape[0]
    # store generated characters
    Y = np.zeros((K, n))

    # initialize hidden state and input
    h = h0 # input a vector (the hidden state at time 0)
    x = x0 # represent the first (dummy) input vector

    for t in range(n):
        a = np.dot(W, h) + np.dot(U, x) + b
        h = np.tanh(a)
        o = np.dot(V, h) + c
        p = softmax(o)
        # randomly select a character based on the output probability scores p
        cp = np.cumsum(p, axis=0)
        a_rand = rng.uniform(size=1)
        ii = np.argmax(cp - a_rand > 0)

        # create one-hot vector
        x = np.zeros((K, 1))
        x[ii] = 1

        # store genereted character
        Y[:, t] = x.flatten()
    return Y 

# 0.4 Implement the forward & backward pass of back-prop
# convert characters to one-hot encoded
def one_hot(chars, char_to_ind, K):
    seq_length = len(chars)
    X = np.zeros((K, seq_length))
    for t, ch in enumerate(chars):
        X[char_to_ind[ch], t] = 1
    return X

def forward_pass(RNN, X, Y, h0):
    U = RNN['U']
    W = RNN['W']
    V = RNN['V']
    b = RNN['b']
    c = RNN['c']

    K, seq_length = X.shape
    m = h0.shape[0]
    # store variables
    A = np.zeros((m, seq_length))
    H = np.zeros((m, seq_length))
    O = np.zeros((K, seq_length))
    P = np.zeros((K, seq_length))
    h = h0
    loss = 0
    for t in range(seq_length):
        x_t = X[:, t].reshape(K, 1)
        y_t = Y[:, t].reshape(K, 1)
        a_t = np.dot(W, h) + np.dot(U, x_t) + b
        h = np.tanh(a_t)
        o_t = np.dot(V, h) + c
        p_t = softmax(o_t)
        # save
        A[:, t] = a_t.flatten()
        H[:, t] = h.flatten()
        O[:, t] = o_t.flatten()
        P[:, t] = p_t.flatten()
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
        'h0': h0
    }
    return loss, cache

def backward_pass(RNN, cache):
    U = RNN['U']
    W = RNN['W']
    V = RNN['V']
    A = cache['A']
    H = cache['H']
    P = cache['P']
    X = cache['X']
    Y = cache['Y']
    h0 = cache['h0']

    K, seq_length = X.shape
    m = h0.shape[0]
    grads = {}
    grads['U'] = np.zeros_like(U)
    grads['W'] = np.zeros_like(W)
    grads['V'] = np.zeros_like(V)
    grads['b'] = np.zeros((m, 1))
    grads['c'] = np.zeros((K, 1))
    dh_next = np.zeros((m, 1))
    for t in reversed(range(seq_length)):
        x_t = X[:, t].reshape(K, 1)
        y_t = Y[:, t].reshape(K, 1)
        h_t = H[:, t].reshape(m, 1)
        a_t = A[:, t].reshape(m, 1)
        p_t = P[:, t].reshape(K, 1)

        #previous hidden state
        if t == 0:
            h_prev = h0
        else:
            h_prev = H[:, t - 1].reshape(m, 1)
        # gradient output
        g = p_t - y_t
        # gradients for V and c
        grads['V'] += np.dot(g, h_t.T)
        grads['c'] += g
        # backprop into hidden layer
        dh = np.dot(V.T, g) + dh_next
        # tanh derivative
        da = dh * (1 - np.tanh(a_t)**2)
        grads['U'] += np.dot(da, x_t.T)
        grads['W'] += np.dot(da, h_prev.T)
        grads['b'] += da
        # pass gradient backward through time
        dh_next = np.dot(W.T, da)
    # Average gradient
    for kk in grads:
        grads[kk] /= seq_length
    # gradient clipping
    for kk in grads:
        grads[kk] = np.clip(grads[kk], -5, 5)
    return grads


# 0.5 Train my RNN usig adam
def initializeAdam(RNN):
    adam= {}
    for key in RNN:
        m = np.zeros_like(RNN[key])
        v = np.zeros_like(RNN[key])
        adam[key] = {
            'm': m,
            'v': v
        }
    return adam

# update step
def adamUpdate(RNN, grads, adam, t, eta):
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    for key in RNN:
        #momentum
        adam[key]['m'] = (beta1 * adam[key]['m'] + (1 - beta1) * grads[key])
        #RMSprop
        adam[key]['v'] = (beta2 * adam[key]['v'] + (1 - beta2) * grads[key]** 2)
        # bias
        m_hat = adam[key]['m'] / (1 - beta1 ** t)
        v_hat = adam[key]['v'] / (1 - beta2 ** t)
        # parameter update
        RNN[key] -= eta * (m_hat / (np.sqrt(v_hat) + eps))
    return RNN, adam

# one-hot matrix to text
def onehotToText(Y, ind_to_char):
    text = ""
    y = Y.shape[1]
    for t in range(y):
        index = np.argmax(Y[:, t])
        text += ind_to_char[index]
    return text

# Train RNN
def trainRNN(book_data, char_to_ind, ind_to_char, RNN, hyper_parameters, n_epochs):
    #n_epochs = 3
    K = len(char_to_ind)
    m = hyper_parameters['m']
    eta = hyper_parameters['eta']
    seq_length =hyper_parameters['seq_length']
    adam = initializeAdam(RNN)
    hprev = np.zeros((m, 1))
    #position in book
    e = 0
    iteration = 1
    smooth_loss = None
    # total update
    maxUpdates = (n_epochs * len(book_data)) // seq_length
    smooth_losses = []
    iterations = []
    # iv
    best_loss = float('inf')
    best_RNN = {}
    for key in RNN:
        best_RNN[key] = RNN[key].copy()
    while iteration <= maxUpdates:
        # reset at end of epoch
        if e > len(book_data) - seq_length - 1:
            e = 0
            hprev = np.zeros((m, 1))
            print("##### new Epoch #####")

        #training sequence
        X_chars = book_data[e:e + seq_length]
        Y_chars = book_data[e + 1:e + seq_length + 1]
        X = one_hot(X_chars, char_to_ind, K)
        Y = one_hot(Y_chars, char_to_ind, K)
        loss, cache = forward_pass(RNN, X, Y, hprev)
        # last hidden state
        hprev = cache['H'][:, -1].reshape(m, 1)
        grads = backward_pass(RNN, cache)
        RNN, adam = adamUpdate(RNN, grads, adam, iteration, eta)
        # smooth loss
        if smooth_loss is None:
            smooth_loss = loss
        else:
            smooth_loss = 0.999 * smooth_loss + 0.001 * loss
        smooth_losses.append(smooth_loss)
        iterations.append(iteration)
        # save best model
        if smooth_loss < best_loss:
            best_loss = smooth_loss
            for key in RNN:
                best_RNN[key] = RNN[key].copy()
        # print loss
        if iteration == 1 or iteration % 10000 == 0:
            print(f"iter = {iteration}, " f" Smooth_loss = {smooth_loss}")
        # synthesize text
        #if iteration % 1000 == 0:
            print("\n#########################")
            # length 200 characters
            Y_generated = synthesize_text(RNN, hprev, X[:, 0:1], 200)
            generated_text = onehotToText(Y_generated, ind_to_char)
            print(generated_text)
            print("############################\n")
        # move through book
        e += seq_length
        iteration += 1
    return best_RNN, smooth_losses, iterations




def main():
    # 0.1 read in data
    book_dir = "./"
    book_data, unique_chars, char_to_ind, ind_to_char, k = read_data(book_dir)
    dataset_char = len(book_data)
    character = book_data[0]
    #print("Total char in dataset", dataset_char)
    #print("Number of unique char (k):", k)
    #print(f"character '{character}' -> index:", char_to_ind[character])
    #print(f"back to char = ", ind_to_char[char_to_ind[character]])

    # 0.2 
    """m = 100
    eta = 0.001
    seq_lenght = 25
    RNN, hyper_parameters = initialize_RNN(
        k,
        m=m,
        eta=eta,
        seq_length=seq_lenght
        )
    #print(f"Shape of U: {RNN['U'].shape}")
    #print(f"Shape of W: {RNN['W'].shape}")
    #print(f"Shape of V: {RNN['V'].shape}")
    #print(f"Shape of b: {RNN['b'].shape}")
    #print(f"Shape of c: {RNN['c'].shape}")
    
    # 0.3
    m = hyper_parameters['m']
    h0 = np.zeros((m, 1))
    x0 = np.zeros((k, 1))
    x0[0] = 1 # dummy starting character
    Y = synthesize_text(RNN, h0, x0, n=200)
    # Convert one-hot vectors to characters
    generated_text = ""
    Yshape = Y.shape[1]
    for t in range(Yshape):
        index = np.argmax(Y[:, t])
        generated_text += ind_to_char[index]
    #print(generated_text)"""

    # 0.4 and i)
    """m = 10
    seq_lenght = 25
    RNN, _ = initialize_RNN(
        k,
        m = m,
        eta=0.001,
        seq_length=seq_lenght
    )
    X_chars = book_data[0:seq_lenght]
    Y_chars = book_data[1:seq_lenght+1]
    X = one_hot(X_chars, char_to_ind, k)
    Y = one_hot(Y_chars, char_to_ind, k)
    h0 = np.zeros((m, 1))
    loss, cache = forward_pass(RNN, X, Y, h0)
    print(f"\nLoss = {loss}")
    grads = backward_pass(RNN, cache)
    y_inices = np.array([char_to_ind[ch] for ch in Y_chars])
    torchgrads = ComputeGradsWithTorch(X, y_inices, h0, RNN)
    print("\n Gradient check:")
    for key in grads:
        difference = np.mean(np.abs(grads[key] - torchgrads[key]))
        print(f"{key}: mean absolute difference = {difference}")"""


    # 0.5 
    m = 100
    RNN, hyper_parameters = initialize_RNN(
        k,
        m=m,
        eta = 0.001,
        seq_length=25
    )
    trained_RNN, smooth_losses, iterations = trainRNN(
        book_data,
        char_to_ind,
        ind_to_char,
        RNN,
        hyper_parameters,
        n_epochs=1
        # 1 epoch = 40000 iterations
        # 2 epoch = 80000
        # 2.5 epoch = 100000
        # 3 epoch = 130000
        # 3.5 epoch = 150000
    )
    # ii
    plt.plot(iterations, smooth_losses)
    plt.xlabel("Update step")
    plt.ylabel("Smooth loss")
    plt.title("Smooth Loss during training")
    plt.show()

    print(trained_RNN)
    # iv 
    """h0 = np.zeros((m, 1))
    x0 = np.zeros((k, 1))
    x0[0] = 1
    Y_final = synthesize_text(
        trained_RNN,
        h0,
        x0,
        1000
    )
    final_text = onehotToText(
        Y_final,
        ind_to_char
    )
    print(f"1000 characters synthesized from my best model\n {final_text}")"""


if __name__ == "__main__":
    main()

