clear all

addpath(genpath('Prox'));
addpath(genpath('tSVD'));
addpath(genpath('utils'));

%% read data and process data 
load('./data/JAFFE.mat');
X = JAFFE200; 
X0 = X;
[n1,n2,n3] = size(X);
label = gnd;

rng(110);

%% construct the dictionary  
opts.denoising_flag=1; 
if opts.denoising_flag
    [n1,n2,n3]=size(X);
    opts.lambda = 1/sqrt(max(n1,n2)*n3);
    opts.mu = 1e-4;
    opts.tol = 1e-5;
    opts.rho = 1.1;
    opts.max_iter = 500;
    opts.DEBUG = 0;
end    
[LL,V] = dictionary_learning(X,opts);

%% test WLogp_TLRR_TF

rng(110);
init.r = 3;
init.Lp = 0.5;
init.alpha = 0.01;
init.beta = 1;
init.mu = 1e-4; 
init.mu_max = 1e+7;
init.rho = 1.1;
init.tol = 1e-4;
init.max_iter = 500;

tic;
[Z_WLogp_TLRR_TF,E] = WLogp_TLRR_TF(X,LL,init);
Z_WLogp_TLRR_TF=tprod(V,Z_WLogp_TLRR_TF);

%% cluster data
t=0.01;
[ mean_nmi_TLRRTF] = ncut_clustering(Z_WLogp_TLRR_TF, label',t );
fprintf('\n ACC: %.4f NMI:%.4f PUR:%.4f\n',mean_nmi_TLRRTF(1),mean_nmi_TLRRTF(2),mean_nmi_TLRRTF(3));
time_WLogp_TLRR_TF = toc;
disp(time_WLogp_TLRR_TF);