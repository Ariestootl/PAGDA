import numpy as np
import scipy

def perturbation_ball(d, r, N, rseed=123):
    '''
    https://blogs.sas.com/content/iml/2016/04/06/generate-points-uniformly-in-ball.html

    d - Dimension of the ball
    r - Radius of the ball

    If Y is drawn from the uncorrelated multivariate normal distribution, then S = Y / ||Y||
    has the uniform distribution on the unit d-sphere. Multiplying S by U^{1/d}, where U has the uniform distribution on the unit interval (0,1),
    creates the uniform distribution in the unit d-dimensional ball. [Harman and Lacko (2019)]
    '''
    np.random.seed(rseed)
    Y = np.random.normal(0,1,size=(N, d))
    u = np.random.uniform(0,1,1)
    r_scaled = r * (u ** (1 / d))
    Y_norm = np.linalg.norm(Y, axis=1, keepdims=True)
    points = (r_scaled.reshape(-1,1) * Y) / Y_norm
    return points