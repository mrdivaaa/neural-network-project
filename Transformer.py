
import os
import numpy as np
from Tokenizer import BPETokenizer


class LayerNorm:
    def __init__(self, dim):
        self.gamma = np.ones(dim)
        self.beta = np.zeros(dim)
        self.eps = 1e-5

    def forward(self, x):
        self.mean = np.mean(x, axis=-1, keepdims=True)
        self.var = np.var(x, axis=-1, keepdims=True)
        self.inv = 1 / np.sqrt(self.var + self.eps)
        self.xhat = (x - self.mean) * self.inv
        return self.xhat * self.gamma + self.beta

    def backward(self, grad):
        self.dgamma = np.sum(grad * self.xhat, axis=(0, 1))
        self.dbeta = np.sum(grad, axis=(0, 1))

        dxhat = grad * self.gamma
        dim = dxhat.shape[-1]

        dx = self.inv / dim * (
            dim * dxhat
            - np.sum(dxhat, axis=-1, keepdims=True)
            - self.xhat * np.sum(
                dxhat * self.xhat,
                axis=-1,
                keepdims=True
            )
        )

        return dx


class NEXUSTransformer:
    def __init__(
        self,
        vocab_size=300,
        embedding_dim=16,
        context_length=3,
        learning_rate=0.001
    ):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.context_length = context_length
        self.lr = learning_rate

        d = embedding_dim

        def init(shape):
            return np.random.randn(*shape) * 0.02

        self.params = {
            "embedding": init((vocab_size, d)),
            "position": init((context_length, d)),

            "Wq": init((d, d)),
            "Wk": init((d, d)),
            "Wv": init((d, d)),
            "Wo": init((d, d)),

            "W1": init((d, d * 4)),
            "b1": np.zeros(d * 4),
            "W2": init((d * 4, d)),
            "b2": np.zeros(d),

            "Wout": init((d, vocab_size)),
            "bout": np.zeros(vocab_size)
        }

        self.norm1 = LayerNorm(d)
        self.norm2 = LayerNorm(d)

        self.m = {
            key: np.zeros_like(value)
            for key, value in self.params.items()
        }

        self.v = {
            key: np.zeros_like(value)
            for key, value in self.params.items()
        }

        self.norm_params = {
            "gamma1": self.norm1.gamma,
            "beta1": self.norm1.beta,
            "gamma2": self.norm2.gamma,
            "beta2": self.norm2.beta
        }

        for key, value in self.norm_params.items():
            self.m[key] = np.zeros_like(value)
            self.v[key] = np.zeros_like(value)

        self.t = 0

        self.mask = np.tril(
            np.ones((context_length, context_length))
        )

    def softmax(self, x):
        x = x - np.max(x, axis=-1, keepdims=True)
        exp = np.exp(x)
        return exp / np.sum(exp, axis=-1, keepdims=True)

    def forward(self, tokens):
        p = self.params

        x = p["embedding"][tokens] + p["position"][
            np.arange(tokens.shape[1])
        ]

        self.x = x

        # Self attention
        n1 = self.norm1.forward(x)
        self.n1 = n1

        Q = n1 @ p["Wq"]
        K = n1 @ p["Wk"]
        V = n1 @ p["Wv"]

        self.Q = Q
        self.K = K
        self.V = V

        scores = Q @ K.transpose(0, 2, 1)
        scores /= np.sqrt(self.embedding_dim)

        scores = np.where(
            self.mask[None, :, :] == 1,
            scores,
            -1e9
        )

        attention = self.softmax(scores)
        self.attention = attention

        context = attention @ V
        self.context = context

        attended = context @ p["Wo"]
        self.attended = attended

        h = x + attended
        self.h = h

        # Feed forward
        n2 = self.norm2.forward(h)
        self.n2 = n2

        z = n2 @ p["W1"] + p["b1"]
        self.z = z

        activation = np.maximum(0, z)
        self.activation = activation

        ff = activation @ p["W2"] + p["b2"]

        output = h + ff
        self.output = output

        logits = output @ p["Wout"] + p["bout"]

        return logits

    def loss(self, logits, targets):
        probabilities = self.softmax(logits)

        batch, seq = targets.shape

        selected = probabilities[
            np.arange(batch)[:, None],
            np.arange(seq)[None, :],
            targets
        ]

        loss = -np.mean(np.log(selected + 1e-10))

        return loss, probabilities

    def backward(self, probabilities, targets):
        p = self.params
        batch, seq = targets.shape

        grad = probabilities.copy()

        grad[
            np.arange(batch)[:, None],
            np.arange(seq)[None, :],
            targets
        ] -= 1

        grad /= batch * seq

        grads = {}

        # Output projection
        grads["Wout"] = self.output.reshape(
            -1, self.embedding_dim
        ).T @ grad.reshape(-1, self.vocab_size)

        grads["bout"] = np.sum(grad, axis=(0, 1))

        doutput = grad @ p["Wout"].T

        # Feed-forward network
        dff = doutput

        grads["W2"] = self.activation.reshape(
            -1, self.embedding_dim * 4
        ).T @ dff.reshape(-1, self.embedding_dim)

        grads["b2"] = np.sum(dff, axis=(0, 1))

        dactivation = dff @ p["W2"].T
        dz = dactivation * (self.z > 0)

        grads["W1"] = self.n2.reshape(
            -1, self.embedding_dim
        ).T @ dz.reshape(-1, self.embedding_dim * 4)

        grads["b1"] = np.sum(dz, axis=(0, 1))

        dn2 = dz @ p["W1"].T

        dh = doutput + self.norm2.backward(dn2)

        # Attention
        dat = dh

        grads["Wo"] = self.context.reshape(
            -1, self.embedding_dim
        ).T @ dat.reshape(-1, self.embedding_dim)

        dcontext = dat @ p["Wo"].T

        dattention = dcontext @ self.V.transpose(0, 2, 1)

        dV = self.attention.transpose(0, 2, 1) @ dcontext

        dscores = self.attention * (
            dattention
            - np.sum(
                dattention * self.attention,
                axis=-1,
                keepdims=True
            )
        )

        dscores *= self.mask[None, :, :]

        scale = np.sqrt(self.embedding_dim)

        dQ = dscores @ self.K / scale
        dK = dscores.transpose(0, 2, 1) @ self.Q / scale

        grads["Wq"] = self.n1.reshape(
            -1, self.embedding_dim
        ).T @ dQ.reshape(-1, self.embedding_dim)

        grads["Wk"] = self.n1.reshape(
            -1, self.embedding_dim
        ).T @ dK.reshape(-1, self.embedding_dim)

        grads["Wv"] = self.n1.reshape(
            -1, self.embedding_dim
        ).T @ dV.reshape(-1, self.embedding_dim)

        dn1 = (
            dQ @ p["Wq"].T
            + dK @ p["Wk"].T
            + dV @ p["Wv"].T
        )

        dx = dh + self.norm1.backward(dn1)

        # Embedding gradients
        embedding_grad = np.zeros_like(p["embedding"])
        position_grad = np.zeros_like(p["position"])

        tokens = self.current_tokens

        np.add.at(
            embedding_grad,
            tokens.ravel(),
            dx.reshape(-1, self.embedding_dim)
        )

        position_grad += np.sum(dx, axis=0)

        grads["embedding"] = embedding_grad
        grads["position"] = position_grad

        grads["gamma1"] = self.norm1.dgamma
        grads["beta1"] = self.norm1.dbeta
        grads["gamma2"] = self.norm2.dgamma
        grads["beta2"] = self.norm2.dbeta

        return grads

    def update(self, grads):
        self.t += 1

        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8

        for key in self.params:
            self.m[key] = (
                beta1 * self.m[key]
                + (1 - beta1) * grads[key]
            )

            self.v[key] = (
                beta2 * self.v[key]
                + (1 - beta2) * grads[key] ** 2
            )

            m_hat = self.m[key] / (1 - beta1 ** self.t)
            v_hat = self.v[key] / (1 - beta2 ** self.t)

            self.params[key] -= self.lr * m_hat / (
                np.sqrt(v_hat) + epsilon
            )

        for key in self.norm_params:
            self.m[key] = (
                beta1 * self.m[key]
                + (1 - beta1) * grads[key]
            )

            self.v[key] = (
                beta2 * self.v[key]
                + (1 - beta2) * grads[key] ** 2
            )

            m_hat = self.m[key] / (1 - beta1 ** self.t)
            v_hat = self.v[key] / (1 - beta2 ** self.t)

            self.norm_params[key][:] -= (
                self.lr * m_hat / (np.sqrt(v_hat) + epsilon)
            )

    def train_step(self, inputs, targets):
        self.current_tokens = inputs

        logits = self.forward(inputs)
        loss, probabilities = self.loss(logits, targets)

        grads = self.backward(probabilities, targets)
        self.update(grads)

        return loss

    def save(self, filename="nexus_model.npz"):
        np.savez(
            filename,
            **self.params,
            gamma1=self.norm1.gamma,
            beta1=self.norm1.beta,
            gamma2=self.norm2.gamma,
            beta2=self.norm2.beta
        )

    def load(self, filename="nexus_model.npz"):
        data = np.load(filename)

        for key in self.params:
            self.params[key] = data[key].copy()

        self.norm1.gamma = data["gamma1"].copy()
        self.norm1.beta = data["beta1"].copy()
        self.norm2.gamma = data["gamma2"].copy()
        self.norm2.beta = data["beta2"].copy()


def create_pairs(tokens, context_length):
    inputs = []
    targets = []

    for i in range(len(tokens) - context_length):
        inputs.append(tokens[i:i + context_length])
        targets.append(tokens[i + 1:i + context_length + 1])

    return np.array(inputs), np.array(targets)


def train():
    with open("training_text.txt", "r", encoding="utf-8") as file:
        text = file.read()

    tokenizer = BPETokenizer(vocab_size=300)

    tokenizer.train(text)
    tokenizer.save("tokenizer.json")
    tokens = tokenizer.encode(text)
    print("Characters:", len(text))
    print("Tokens:", len(tokens))
    print("Unique tokens:", len(set(tokens)))
    print("Training data size:", len(train_tokens) if "train_tokens" in globals() else "Not split yet")
    split = int(len(tokens) * 0.9)

    train_tokens = tokens[:split]
    val_tokens = tokens[split:]

    context_length = 3

    train_x, train_y = create_pairs(
        train_tokens, context_length
    )

    val_x, val_y = create_pairs(
        val_tokens, context_length
    )

    if len(train_x) == 0:
        raise ValueError("Not enough training tokens.")

    model = NEXUSTransformer(
        vocab_size=len(tokenizer.vocab),
        embedding_dim=16,
        context_length=context_length
    )

    print("Vocabulary:", len(tokenizer.vocab))
    print("Training examples:", len(train_x))
    print("Validation examples:", len(val_x))

    epochs = 100
    batch_size = 8

    for epoch in range(epochs):
        indices = np.random.permutation(len(train_x))
        losses = []

        for i in range(0, len(train_x), batch_size):
            batch = indices[i:i + batch_size]

            loss = model.train_step(
                train_x[batch],
                train_y[batch]
            )

            losses.append(loss)

        if epoch % 10 == 0:
            train_loss = np.mean(losses)

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Loss: {train_loss:.6f}"
            )

    model.save("nexus_model.npz")

    print("\nTraining complete.")
    print("Model saved to nexus_model.npz")

    if len(val_x) > 0:
        model.current_tokens = val_x
        logits = model.forward(val_x)
        val_loss, _ = model.loss(logits, val_y)

        print("Validation loss:", val_loss)


if __name__ == "__main__":
    train()
