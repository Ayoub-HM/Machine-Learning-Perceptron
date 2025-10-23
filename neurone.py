import random
import math


class Neurone:
    def __init__(self):
        self.w1 = random.uniform(-1, 1)
        self.w2 = random.uniform(-1, 1)
        self.b = random.uniform(-1, 1)

    def activation(self, x):
        return 1 / (1 + math.exp(-x))

    def predire(self, x1, x2):
        z = self.w1 * x1 + self.w2 * x2 + self.b
        return 1 if self.activation(z) > 0.5 else 0

    def precision(self, X, y):
        correct1 = 0
        for j in range(len(X)):
            x1, x2 = X[j]
            if self.predire(x1, x2) == y[j]:
                correct1 += 1
        precision1 = correct1 / len(X)
        return precision1



    def entrainer(self, X, y, taux=0.1, epochs=100):
        p1=self.precision(X, y)
        print(f"Précision initial: {p1*100:.1f}%")
        for _ in range(epochs):
            for i in range(len(X)):
                x1, x2 = X[i]
                z = self.w1 * x1 + self.w2 * x2 + self.b
                prediction = self.activation(z)
                erreur = y[i] - prediction

                self.w1 += taux * erreur * x1
                self.w2 += taux * erreur * x2
                self.b += taux * erreur

        p1=self.precision(X, y)
        print(f"Précision final d'entrainement: {p1*100:.1f}%")