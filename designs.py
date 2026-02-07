import math
import numpy as np
import scipy as sc
from functools import reduce
from itertools import product, permutations

import jax
import jax.numpy as jp
from jax import config
config.update("jax_enable_x64", True)
config.update('jax_platform_name', 'cpu')

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

np.set_printoptions(precision=3, suppress=True)

##########################################################################################

def rand_dm(d, r=1):
    A = np.random.randn(d,r) + 1j*np.random.randn(d,r)
    A = A @ A.conj().T
    return A/A.trace()

def rand_ket(d):
    psi = np.random.randn(d) + 1j*np.random.randn(d)
    return psi/np.linalg.norm(psi)

def rand_herm(d):
    A = np.random.randn(d,d) + 1j*np.random.randn(d,d)
    return A + A.conj().T

def kron(*A):
    return reduce(np.kron, A)

def tensor_power(A, t):
    return kron(*[A]*t)

def permutation_operators(d, t):
    return np.array([sum([np.outer(kron(*[np.eye(d)[i] for i in np.array(prod)[np.array(perm)]]),\
                          kron(*[np.eye(d)[i] for i in prod]))\
                            for prod in product(np.arange(d), repeat=t)])
                                    for perm in permutations(np.arange(t))])

def symmetric_projector(d, t):
    return sum(permutation_operators(d, t))/math.factorial(t)

def haar_moment(d, t):
    Pi = symmetric_projector(d,t)
    return Pi/Pi.trace()

##########################################################################################

def frame_potential_minimum(d, t):
    return 1/sc.special.binom(d+t-1, t)

def minimum_design_elements(d, t):
    return sc.special.binom(d-1+np.floor(t/2), np.floor(t/2))*\
           sc.special.binom(d-1+np.ceil(t/2), np.ceil(t/2))

def minimize_frame_potential(d, n, t, unbiased=True):
    min_fp = frame_potential_minimum(d, t)
    if unbiased:
        @jax.jit
        def frame_potential(V):
            R = V[:d*n].reshape(d, n) + 1j*V[d*n:].reshape(d, n)
            R = R/jp.linalg.norm(R, axis=0)
            return ((1/n**2)*jp.sum(abs(R.conj().T @ R)**(2*t)) - min_fp)**2
    else:
        @jax.jit
        def frame_potential(V):
            R = V[:d*n].reshape(d, n) + 1j*V[d*n:].reshape(d, n)
            norms = jp.linalg.norm(R, axis=0)
            R = R/norms
            p = norms/jp.sum(norms)
            P = jp.outer(p, p)
            return (jp.sum(P*abs(R.conj().T @ R)**(2*t)) - min_fp)**2
    result = sc.optimize.minimize(frame_potential, np.random.randn(2*d*n),\
                                    jac=jax.jit(jax.jacrev(frame_potential)),\
                                    tol=1e-32, options={"disp": True, "maxiter": 10000})
    V = result.x
    R = V[:d*n].reshape(d, n) + 1j*V[d*n:].reshape(d, n)
    norms = np.linalg.norm(R, axis=0)
    R = R/norms
    p = np.ones(n)/n if unbiased else norms/np.sum(norms)
    S = np.array([np.outer(_, _.conj()) for _ in R.T])
    E = np.array([d*p[i]*S[i] for i in range(n)])
    G = np.array([[(a@b).trace() for b in S] for a in S]).real
    P = np.array([[(a@b).trace() for b in S] for a in E]).real
    return {"d": d, "n": n, "t": t, "p": p, "R": R.T, "S": S, "E": E, "G": G, "P": P, "result": result}

##########################################################################################

def symplectic_product(p, q):
    return p[1]*q[0] - p[0]*q[1]

def symplectic_indices(d):
    return [np.array(_) for _ in product(list(range(d)), repeat=2)]

def wh_operators(d, return_matrices=True, qp=False):
    w = np.exp(2*np.pi*1j/d)
    tau = -np.exp(1j*np.pi/d)
    Z = np.diag([w**i for i in range(d)])
    F = lambda d: np.array([[w**(i*j) for j in range(d)] for i in range(d)])/np.sqrt(d)
    X = F(d).conj().T @ Z @ F(d)
    D = lambda qp: tau**(qp[0]*qp[1]) * np.linalg.matrix_power(X, qp[0]) @ np.linalg.matrix_power(Z, qp[1]) 
    if return_matrices:
        if qp:
            return np.array([[D([q,p]) for p in range(d)] for q in range(d)])
        else:
            return np.array([D([q,p]) for p in range(d) for q in range(d)])
    else:
        return D

def test_wh_operators(d):
    tau = -np.exp(1j*np.pi/d)
    D = wh_operators(d, return_matrices=False)
    indices = symplectic_indices(d)
    return np.all([np.allclose(D(index).conj().T, D(-index)) for index in indices]) and\
           np.all([np.allclose(D(i) @ D(j), tau**symplectic_product(i,j)*D(i+j)) for j in indices for i in indices]) and\
           np.all([np.allclose(D(p+d*q), D(p) if d % 2 != 0 else (-1.0)**symplectic_product(p,q) * D(p)) for q in indices for p in indices])

##########################################################################################

def SL2Z(dbar):
    operators = []
    for alpha, beta, gamma, delta in product(list(range(dbar)), repeat=4):
        F = np.array([[alpha, beta], [gamma, delta]])
        if np.isclose(np.linalg.det(F) % dbar, 1):
            operators.append(F)
    return operators

def egcd(a, b):
    if a == 0:
        return (b, 0, 1)
    else:
        g, y, x = egcd(b % a, a)
        return (g, x - (b // a) * y, y)

def modular_inverse(a, m):
    g, x, y = egcd(a, m)
    if g != 1:
        raise Exception("modular inverse does not exist!")
    else:
        return x % m
    
def is_prime(dbar, F):
    alpha, beta, gamma, delta = F.flatten()
    return not np.isclose(beta, 0) and np.isclose(egcd(beta, dbar)[0], 1)

def split_nonprime(d, F):
    dbar = d if d % 2 != 0 else 2*d
    alpha, beta, gamma, delta = F.flatten()
    good_x = None
    for x in range(dbar):
        if (delta + x * beta) % dbar != 0 and egcd(delta + x*beta, dbar)[0] == 1:
            good_x = x
            break
    F1 = np.array([[0,-1],[1, x]]) % dbar
    F2 = np.array([[gamma + x*alpha, delta + x*beta], [-alpha, -beta]]) % dbar
    return F1, F2

def prime_SL2Z_unitary(d, F):
    dbar = d if d % 2 != 0 else 2*d
    tau = -np.exp(1j*np.pi/d)
    alpha, beta, gamma, delta = F.flatten()
    return np.array([[tau**((modular_inverse(beta, dbar)*(alpha*s**2 - 2*r*s + delta*r**2)))\
                      for s in range(d)] for r in range(d)])/np.sqrt(d)

def remove_phase_equivalent_matrices(matrices):
    seen = set()
    unique_matrices = []
    for matrix in matrices:
        matrix_tuple = tuple(map(tuple, np.round(np.kron(matrix, matrix.conj()), decimals=8)))
        if matrix_tuple not in seen:
            seen.add(matrix_tuple)
            unique_matrices.append(matrix)
    return unique_matrices

def symplectic_rotations(d):
    dbar = d if d % 2 != 0 else 2*d
    Fs = SL2Z(dbar)
    return np.array([prime_SL2Z_unitary(d, F) if is_prime(dbar, F)\
                    else reduce(np.matmul,\
                        [prime_SL2Z_unitary(d, _) for _ in split_nonprime(d, F)]) for F in Fs])

# Does this give the right cardinality in even dimensions?
def clifford_operators(d, prune=True):
    dbar = d if d % 2 != 0 else 2*d
    D = wh_operators(d)
    V = symplectic_rotations(d)
    C = np.array([t @ r for r in V for t in D])
    return np.array(remove_phase_equivalent_matrices(C)) if prune else C

def clifford_cardinality(d):
    return d**3*(d**2 - 1)

def test_clifford_operators(d):
    w = np.exp(2*np.pi*1j/d)
    indices = symplectic_indices(d)
    D = wh_operators(d, return_matrices=False)
    dbar = d if d % 2 != 0 else 2*d
    Fs = SL2Z(dbar)
    V = symplectic_rotations(d)
    good = []
    for i, F in enumerate(Fs):
        for chi in indices:
            U = D(chi) @ V[i]
            for p in indices:
                good.append(np.allclose(U @ D(p) @ U.conj().T, w**symplectic_product(chi, F @ p)*D(F @ p)))
    return np.all([np.all(good) and \
           np.all([np.all([np.allclose(D(F @ p), V[i] @ D(p) @ V[i].conj().T)\
                           for i, F in enumerate(Fs)]) for p in indices])])

##########################################################################################

def orbit(A, psi):
    return np.einsum('aij,j->ai', A, psi).reshape(A.shape[0], -1)

##########################################################################################

def minimize_clifford_frame_potential(d, t, C=None):
    if type(C) == type(None):
        C = clifford_operators(d)
    n = len(C)
    min_fp = frame_potential_minimum(d, t)
    @jax.jit
    def obj(V):
        V = V.reshape(2, d)
        psi = V[0] + 1j*V[1]
        psi = psi/jp.linalg.norm(psi)
        R = jp.einsum('aij,j->ai', C, psi).reshape(n, -1)
        return (jp.sum(abs(R @ R.conj().T)**(2*t))/n**2 - min_fp)**2 

    result = sc.optimize.minimize(obj, np.random.randn(2*d), jac=jax.jit(jax.jacrev(obj)),\
                                 tol=1e-26, options={"disp": True, "maxiter": 2000})
    V = result.x.reshape(2, d)
    psi = V[0] + 1j*V[1]
    psi = psi/jp.linalg.norm(psi)
    R = np.einsum('aij,j->ai', C, psi).reshape(n, -1)
    p = np.ones(n)/n 
    S = np.array([np.outer(_, _.conj()) for _ in R])
    E = np.array([d*p[i]*S[i] for i in range(n)])
    G = np.array([[(a@b).trace() for b in S] for a in S]).real
    P = np.array([[(a@b).trace() for b in S] for a in E]).real
    return {"d": d, "n": n, "t": t, "p": p, "psi": psi, "R": R, "S": S, "E": E, "G": G, "P": P, "result": result}

##########################################################################################

def minimize_clifford_and_wh_frame_potential(d, C=None):
    if type(C) == type(None):
        C = clifford_operators(d)
    n = len(C)
    D = wh_operators(d)
    true2, true3 = frame_potential_minimum(d, 2), frame_potential_minimum(d, 3)
    @jax.jit
    def obj(V):
        V = V.reshape(2, d)
        psi = V[0] + 1j*V[1]
        psi = psi/jp.linalg.norm(psi)
        R_C = jp.einsum('aij,j->ai', C, psi).reshape(n, -1)
        R_WH = jp.einsum('aij,j->ai', D, psi).reshape(d**2, -1)
        return (jp.sum(abs(R_C @ R_C.conj().T)**6)/n**2 - true3)**2\
             + (jp.sum(abs(R_WH @ R_WH.conj().T)**4)/d**4 - true2)**2
    result = sc.optimize.minimize(obj, np.random.randn(2*d), jac=jax.jit(jax.jacrev(obj)),\
                                tol=1e-24, method="SLSQP", options={"disp": True, "maxiter": 2000})
    V = result.x.reshape(2, d)
    psi = V[0] + 1j*V[1]
    psi = psi/jp.linalg.norm(psi)
    R_WH = np.einsum('aij,j->ai', D, psi).reshape(d**2, -1)
    G_WH = abs(R_WH @ R_WH.conj().T)**2
    S_WH = np.array([np.outer(r, r.conj()) for r in R_WH])
    R_C = np.einsum('aij,j->ai', C, psi).reshape(n, -1)
    G_C = abs(R_C @ R_C.conj().T)**2
    S_C = np.array([np.outer(r, r.conj()) for r in R_C])
    return {"d": d, "n": n, "psi": psi, "R_WH": R_WH, "G_WH": G_WH, "S_WH": S_WH,\
            "R_C": R_C, "G_C": G_C, "S_C": S_C, "result": result}

##########################################################################################

def prime_mubs(d):
    w = np.exp(2*np.pi*1j/d)
    D = wh_operators(d, qp=True)
    return np.array([[sum([w**(-j*r)*D[(m*r)%d, r] for r in range(d)])/d for j in range(d)] for m in range(d)]+\
                    [[sum([w**(-j*r)*D[r,0] for r in range(d)])/d for j in range(d)]])