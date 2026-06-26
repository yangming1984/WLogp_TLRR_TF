clear all

addpath(genpath('Prox'));
addpath(genpath('tSVD'));
addpath(genpath('utils'));

%% generate data and process data
rng(200);           

n1 = 60;
n2 = 200;
n3 = 60;
k = 5;
m = round(n2 / k);
r = 5;

label_m = ones(m, 1) * (1:k);
label = label_m(:);

transform.L = @fft;
transform.l = n3;
transform.inverseL = @ifft;

Data = rand(n1, n2, n3);
U = tsvd(Data, transform);
D = U(:, 1:(r * k), :);

Ai = cell(k, 1);
Zi = cell(k, 1);
Xi = cell(k, 1);
Z = zeros(m * k, m * k, n3);

for i = 1:k
    Aind = (i - 1) * r + 1:i * r;
    Ai{i} = D(:, Aind, :);

    Zind = (i - 1) * m + 1:i * m;
    Zi{i} = randn(r, m, n3);
    Z(Aind, Zind, :) = Zi{i};

    Xi{i} = tprod(Ai{i}, Zi{i});
end

X0 = cat(2, Xi{:});
X = X0;

%% add noise
current_ratio = 0.05; 
S = zeros(n1, n2, n3);
Somega = randsample(n1 * n2 * n3, ...
    round(n1 * n2 * n3 * current_ratio));

minI = min(X0(:));
maxI = max(X0(:));
S(Somega) = minI + (maxI - minI) .* rand(length(Somega), 1);

X = X0 + 1.5 * S;

%% Gaussian noise
X = X + 0.2 * randn(size(X0));

%% construct the dictionary
opts.denoising_flag = 1;
if opts.denoising_flag
    [n1, n2, n3] = size(X);
    opts.lambda = 1 / sqrt(max(n1, n2) * n3);
    opts.mu = 1e-4;
    opts.tol = 1e-6;
    opts.rho = 1.2;
    opts.max_iter = 800;
    opts.DEBUG = 0;
end
tic;
[LL, V] = dictionary_learning(X, opts);
time_dictionary = toc;
fprintf('Dictionary learning time: %.4f s\n', time_dictionary);

%% test ours
rng(200);

alpha = 0.001;
beta = 0.1;

init.r = round(2 * r);
init.Lp = 0.5;
init.alpha = alpha;      % L1 norm
init.beta = beta;        % L2log norm
init.mu = 1e-4;
init.mu_max = 1e7;
init.rho = 1.1;
init.tol = 1e-3;
init.max_iter = 500;

tic;
[Z_WLogp_TLRR_TF, E, obj] = WLogp_TLRR_TF(X, LL, init);
Z_WLogp_TLRR_TF = tprod(V, Z_WLogp_TLRR_TF);

%% cluster data
t = 0.01;
mean_nmi_New = ncut_clustering(Z_WLogp_TLRR_TF, label', t);

fprintf('\nACC: %.4f NMI: %.4f PUR: %.4f\n', ...
    mean_nmi_New(1), mean_nmi_New(2), mean_nmi_New(3));

time_New = toc;
disp(time_New);
