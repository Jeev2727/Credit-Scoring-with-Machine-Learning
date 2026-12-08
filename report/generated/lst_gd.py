def _loss_grad(self, theta, A, y, s, S, reg):
    m = A @ theta
    loss = np.sum(s * (np.logaddexp(0.0, m) - y * m)) / S + 0.5 * self.lam * np.sum((reg * theta) ** 2)
    grad = A.T @ (s * (expit(m) - y)) / S + self.lam * reg * theta
    return loss, grad

def fit(self, X, y, sample_weight=None):
    if isinstance(X, pd.DataFrame):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
    y = np.asarray(y, dtype=float)
    A = self._design(X)
    s = self._weights(y, sample_weight)
    S = s.sum()
    reg = np.r_[np.ones(A.shape[1] - 1), 0.0]

    M = (A * s[:, None]).T @ A / S
    self.lipschitz_ = 0.25 * np.linalg.eigvalsh(M).max() + self.lam
    step = 1.0 / self.lipschitz_

    theta = np.zeros(A.shape[1])
    z, t = theta.copy(), 1.0
    history, converged = [], False
    for it in range(1, self.max_iter + 1):
        loss_z, g = self._loss_grad(z, A, y, s, S, reg)
        if np.max(np.abs(g)) < self.tol:
            theta, converged = z, True
            break
        theta_new = z - step * g
        if self.accelerated:
            t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
            # adaptive restart (O'Donoghue & Candes, 2015) when momentum points uphill
            if g @ (theta_new - theta) > 0:
                t_new, z = 1.0, theta_new
            else:
                z = theta_new + ((t - 1) / t_new) * (theta_new - theta)
            t = t_new
        else:
            z = theta_new
        theta = theta_new
        if self.record_history:
            history.append(loss_z)
    self.n_iter_ = it
    self.converged_ = converged
    self.coef_ = theta[:-1][None, :]
    self.intercept_ = np.array([theta[-1]])
    self.classes_ = np.array([0, 1])
    self.final_loss_, g = self._loss_grad(theta, A, y, s, S, reg)
    self.final_grad_norm_ = float(np.max(np.abs(g)))
    self.loss_history_ = np.array(history)
    self.sum_weights_ = S
    return self