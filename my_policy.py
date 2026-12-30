import numpy as np

def policy_action(params, observation):
    observation = np.clip(observation, -1, 1)

    W1 = params[:256].reshape(8,32)
    b1 = params[256:288]

    W2 = params[288:416].reshape(32,4)
    b2 = params[416:420]

    h = np.tanh(np.dot(observation, W1) + b1)
    logits = np.dot(h, W2) + b2

    return np.argmax(logits)