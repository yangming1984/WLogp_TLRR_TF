function pred_label_aligned = align_cluster_label(true_label, pred_label)

true_label = true_label(:);
pred_label = pred_label(:);

pred_label_aligned = pred_label;

cluster_ids = unique(pred_label);

for i = 1:length(cluster_ids)
    c = cluster_ids(i);
    idx = pred_label == c;

    if sum(idx) > 0
        pred_label_aligned(idx) = mode(true_label(idx));
    end
end

end
