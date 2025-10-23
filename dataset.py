import random


def creer_donnees(n=100):
    classe0 = [(random.uniform(0, 10), random.uniform(0, 10)) for _ in range(n)]
    classe1 = [(random.uniform(-10, 0), random.uniform(0, 10)) for _ in range(n)]
    return classe0, classe1


def diviser_donnees(classe0, classe1, ratio=0.8):
    random.shuffle(classe0)
    random.shuffle(classe1)

    sep0 = int(len(classe0) * ratio)
    sep1 = int(len(classe1) * ratio)

    X_train = classe0[:sep0] + classe1[:sep1]
    y_train = [0] * len(classe0[:sep0]) + [1] * len(classe1[:sep1])

    X_test = classe0[sep0:] + classe1[sep1:]
    y_test = [0] * len(classe0[sep0:]) + [1] * len(classe1[sep1:])

    return X_train, y_train, X_test, y_test



