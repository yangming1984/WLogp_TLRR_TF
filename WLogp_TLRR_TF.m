function [Z,E,N] = WLogp_TLRR_TF(X,A,init)
[n1,n2,n3] = size(X);
[~,n4,~] = size(A);

%% initialize parameters 
r = init.r;
alpha = init.alpha; 
beta = init.beta; 
mu = init.mu;
mu_max = init.mu_max;
rho = init.rho;
tol = init.tol;
max_iter = init.max_iter;
Lp = init.Lp;

%% initialize tensors
Z = zeros(n4,n2,n3);
J = Z;
Y1 = Z;
E = zeros(n1,n2,n3);
Y2 = E;
N = E;
L = zeros(n4,r,n3);
D = zeros(r,r,n3);
Dhat = ones(r,n3,r);
Y3 = zeros(r,n3,r);
R = zeros(r,n2,n3);

% pre compute
Ain = t_inverse(A);
AT = tran(A);
iter = 0;
max_inner = 1;

while iter < max_iter
    iter = iter + 1;

    % update J
    J_pre = J;
    Q1 = Z+Y1/mu;
    Q2 = X-E-N+Y2/mu;
    J = tprod(Ain, Q1+tprod(AT,Q2));

    % update Z
    Z_pre = Z;
    LDR = abs(tprod(tprod(L,D),R));
    Z = (1/(1+mu))*(LDR + mu*J - Y1);

    % update Dhat
    sX = [r,r,n3];
    Dhat_pre = Dhat;
    D_vector = D(:);
    Y3_vector = Y3(:);
    [Dhat_vector, ~] = wshrinkObj_weight(D_vector - (Y3_vector./mu),1./mu,sX, 1,3);
    Dhat = reshape(Dhat_vector, r,n3,r);

    % update L, R, and D
    [L,D,R] = ldr_WLogp_TLRR_TF(Z,r,Dhat,Y3,mu,max_inner);

    % update E
    E_pre = E;
    tmp = X - tprod(A,J) + Y2/mu;
    R2 = tmp - N;
    E = prox_Lq(R2,alpha/mu,Lp);

    % update N
    N_pre = N;
    R3 = tmp - E;
    Qtran=permute(R3,[1,3,2]);
    Qm=zeros(n1*n3,n2);
    for k=1:n2
        Qk=Qtran(:,:,k);
        Qm(:,k)=Qk(:);
    end        
    QmE=solve_l1l2LD(Qm,beta/mu);
    Et=zeros(n1,n3,n2);
    for k=1:n2
        Et(:,:,k)=reshape(QmE(:,k),n1,n3);
    end
    N=permute(Et,[1,3,2]);

    % check convergence
    leq1 = Z-J;
    leq2 = X-tprod(A,J)-E-N;
    leq3 = Dhat-permute(D,[1,3,2]);
    leqm1 = max(abs(leq1(:)));
    leqm2 = max(abs(leq2(:)));
    leqm3 = max(abs(leq3(:)));
    
    difJ = max(abs(J(:)-J_pre(:)));
    difE = max(abs(E(:)-E_pre(:)));
    difZ = max(abs(Z(:)-Z_pre(:)));
    difN = max(abs(N(:)-N_pre(:)));
    difDhat = max(abs(Dhat(:)-Dhat_pre(:)));

    err = max([leqm1,leqm2,leqm3,difJ,difZ,difE,difN,difDhat]);

    disp(['iter ', num2str(iter), ' err=', num2str(err)]);

    if err < tol
        break
    end

    Y1 = Y1 + mu*leq1;
    Y2 = Y2 + mu*leq2;
    Y3 = Y3 + mu*leq3;

    % update mu
    mu = min(rho*mu, mu_max);   
end

end