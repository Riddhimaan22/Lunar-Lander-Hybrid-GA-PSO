import numpy as np

def policy_action(params, observation):
    observation = np.clip(observation, -1, 1)

    # 🔥 UPDATED SHAPES
    W1 = params[:128].reshape(8,16)
    b1 = params[128:144]

    W2 = params[144:208].reshape(16,4)
    b2 = params[208:212]

    h = np.tanh(np.dot(observation, W1) + b1)
    logits = np.dot(h, W2) + b2

    return np.argmax(logits)
