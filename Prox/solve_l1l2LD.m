function [E] = solve_l1l2LD(W, lambda)
    n = size(W,2);
    E = W;
    for i=1:n
        E(:,i) = solve_l2(W(:,i), lambda);
    end
end
% 
function [x] = solve_l2(w, lambda)
    % min lambda*|x|_2 + 1/2*|x-w|_2^2
    nw = norm(w);
    xi = (nw - 1)/2 + sqrt((1 + nw)^2 / 4 - lambda);
    %if nw>lambda
    if ((xi - nw)^2)/2 + lambda*log(1 + xi) <= (nw^2)/2 && xi > 0 && (1 + nw)^2 > 4*lambda
        %x = (nw-lambda)*w/nw;
        x = xi * w / nw;
    else
        x = zeros(length(w),1);
    end

% function [x] = solve_l2(w,lambda)
% % min lambda |x|_2 + |x-w|_2^2
% nw = norm(w);
% if nw>lambda
%     x = (nw-lambda)*w/nw;
% else
%     x = zeros(length(w),1);
% end
end