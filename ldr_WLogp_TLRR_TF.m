function [L,D,R] = ldr_WLogp_TLRR_TF(X,rnk,Dhat,Y3,mu,max_inner)
[n1,n2,n3] = size(X);
Z1 = X;
r = rnk;

L1=zeros(n1,r,n3);
R1=zeros(r,n2,n3);

nh3 = ceil((1+n3)/2);
k = 0;

X1 = fft(X,[],3);

% update L and R using CSVD-QR
for k=1:nh3
    R{k} = rand(r,n2);
    i = 0;
    while i<max_inner
        i = i+1;
        [L11,~] = qr(X1(:,:,k)*(R{k}'));
        L{k}=L11(:,1:r); 
        [R11,~]=qr(X1(:,:,k)'*L{k});
        R{k}=R11(:,1:r)';
        %D{k}=R12(1:r,1:r)';
    end
end
for k=(nh3+1):n3
    L{k}=conj(L{n3-k+2});
    %D{k}=D{n3-k+2};
    R{k}=conj(R{n3-k+2});
end

for k=1:n3
    L1(:,:,k)=L{k};
    R1(:,:,k)=R{k};
end

L1=ifft(L1,[],3);
R1=ifft(R1,[],3);

% update D
M = permute(Dhat + Y3./mu,[1,3,2]);
LZR = tprod(tprod(tran(L1),Z1),tran(R1));
D = (1/(1+mu))*(LZR + mu*M);

L = L1;
R = R1;

end