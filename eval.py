import numpy as np
from sklearn.metrics import pairwise

def RetrievalEvaluation(model_fea,skt_fea, model_label, depth_label, testMode=1):
    '''
    model_label: model_label for training example
    depth_label: label for testing example
    testMode:
        1) use test as query, find relevant examples in training data
        2) use test as query, find relevant examples in the testing data
    '''
    distM = pairwise.euclidean_distances( skt_fea,model_fea)
    # distM = pairwise.cosine_distances( skt_fea,model_fea)

    def get_C_depth(train_label, test_label):
        C_depth = np.zeros(test_label.shape)
        unique_labels = np.unique(test_label)
        for i in range(unique_labels.shape[0]):  ### find the numbers
            tmp_index_test = np.where(test_label == unique_labels[i])[0]  ## for sketch index
            tmp_index_train = np.where(train_label == unique_labels[i])[0]  ## for shape index
            C_depth[tmp_index_test] = tmp_index_train.shape[0]
        return C_depth.astype(int)

    C_depth = get_C_depth(model_label, depth_label)
    C_depth = C_depth.astype(int)

    if testMode == 1:
        C = C_depth
        rankArray = np.zeros((distM.shape[0], distM.shape[1]))
    elif testMode == 2:
        C = C_depth - 1
        rankArray = np.zeros((distM.shape[0], distM.shape[1] - 1))

    nb_of_query = C.shape[0]
    p_points = np.zeros((nb_of_query, np.amax(C)))
    ap = np.zeros(nb_of_query)
    nn = np.zeros(nb_of_query)
    ft = np.zeros(nb_of_query)
    st = np.zeros(nb_of_query)
    dcg = np.zeros(nb_of_query)
    e_measure = np.zeros(nb_of_query)

    for qqq in range(nb_of_query):
        temp_dist = distM[qqq]
        s = list(temp_dist)
        R = sorted(range(len(s)), key=lambda k: s[k])
        if testMode == 1:
            model_label_l = model_label[R]
            numRetrieval = distM.shape[1]
            G = np.zeros(numRetrieval)
            rankArray[qqq] = R
        elif testMode == 2:
            model_label_l = model_label[R[1:]]
            numRetrieval = distM.shape[1] - 1
            G = np.zeros(numRetrieval)
            rankArray[qqq] = R[1:]

        for i in range(numRetrieval):
            if model_label_l[i] == depth_label[qqq]:
                G[i] = 1

        G_sum = np.cumsum(G)
        r_points = np.zeros(C[qqq])
        for i in range(C[qqq]):
            r_points[i] = np.where(G_sum == (i + 1))[0][0] + 1
        r_points_int = np.array(r_points, dtype=int)

        p_points[qqq][:int(C[qqq])] = G_sum[r_points_int - 1] / r_points

        ap[qqq] = np.mean(p_points[qqq][:int(C[qqq])])
        nn[qqq] = G[0]
        ft[qqq] = G_sum[C[qqq] - 1] / C[qqq]
        st[qqq] = G_sum[min(2 * C[qqq] - 1, G_sum.size - 1)] / C[qqq]
        p_32 = G_sum[min(31, G_sum.size - 1)] / min(32, G_sum.size)
        r_32 = G_sum[min(31, G_sum.size - 1)] / C[qqq]
        if p_32 == 0 and r_32 == 0:
            e_measure[qqq] = 0
        else:
            e_measure[qqq] = 2 * p_32 * r_32 / (p_32 + r_32)

        if testMode == 1:
            NORM_VALUE = 1 + np.sum(1 / np.log2(np.arange(2, C[qqq] + 1)))
            dcg_i = 1 / np.log2(np.arange(2, len(R) + 1)) * G[1:]
            dcg_i = np.insert(dcg_i, 0, G[0])
            dcg[qqq] = np.sum(dcg_i, axis=0) / NORM_VALUE
        elif testMode == 2:
            NORM_VALUE = 1 + np.sum(1 / np.log2(np.arange(2, C[qqq] + 1)))
            dcg_i = 1 / np.log2(np.arange(2, len(R[1:]) + 1)) * G[1:]
            dcg_i = np.insert(dcg_i, 0, G[0])
            dcg[qqq] = np.sum(dcg_i, axis=0) / NORM_VALUE


    nn_av = np.mean(nn)
    ft_av = np.mean(ft)
    st_av = np.mean(st)
    dcg_av = np.mean(dcg)
    e_av = np.mean(e_measure)
    map_ = np.mean(ap)

    print(f"NN : {nn_av * 100:.2f}\nFT : {ft_av * 100:.2f}\nST : {st_av * 100:.2f}\n"
          f"EE : {e_av * 100:.2f}\nDCG : {dcg_av * 100:.2f}\nMAP : {map_ * 100:.2f}")
    return map_

def evaluation_metric(model_fea,skt_fea,  view_label,sketch_label,dist_type = 'euclidean'):
    distance_matrix = pairwise.euclidean_distances( skt_fea,model_fea)

    num_testsketch_samples = sketch_label.shape[0]
    num_view_samples = view_label.shape[0]
    sketch_num = num_testsketch_samples
    view_num = num_view_samples

    np.set_printoptions(suppress=True)
    index_label = np.zeros((view_label.shape[0],))
    view_label_count = {}
    view_label_list = list(np.reshape(view_label, (num_view_samples,)))
    view_label_set = set(view_label_list)
    count = 0
    for i in view_label_set:
        view_label_count[i] = view_label_list.count(i)
        index_label[count:count+view_label_count[i]] = np.arange(view_label_count[i])
        count+=view_label_count[i]

    Av_NN = np.zeros((sketch_num, 1))
    Av_FT = np.zeros((sketch_num, 1))
    Av_ST = np.zeros((sketch_num, 1))
    Av_E = np.zeros((sketch_num, 1))
    Av_DCG = np.zeros((sketch_num, 1))

    for j in range(sketch_num):
        true_label = sketch_label[j]
        view_label_num = view_label_count[true_label]
        dist_sort_index = np.zeros((num_view_samples, 1), dtype=int)
        if dist_type == 'euclidean':
            dist_sort_index = np.argsort(distance_matrix[j], axis=0)
        elif dist_type == 'cosine':
            dist_sort_index = np.argsort(-distance_matrix[j],axis = 0)
        dist_sort_index = np.reshape(dist_sort_index, (num_view_samples,))

        view_label_sort = view_label[dist_sort_index]

        b = np.array([[0]])
        view_label_sort = np.insert(view_label_sort, 0, values=b, axis=0)

        G = np.zeros((view_num + 1, 1))
        for i in range(1, view_num + 1):
            if true_label == view_label_sort[i]:
                G[i] = 1
        G_sum = G.cumsum(0)

        NN = G[1]
        FT = G_sum[view_label_num] / view_label_num
        ST = G_sum[2 * view_label_num] / view_label_num

        P_32 = G_sum[32] / 32
        R_32 = G_sum[32] / view_label_num
        if (P_32 == 0) and (R_32 == 0):
            Av_E[j] = 0
        else:
            Av_E[j] = 2 * P_32 * R_32 / (P_32 + R_32)

        # 计算DCG
        NORM_VALUE = 1 + np.sum(1. / np.log2(np.arange(2, view_label_num + 1)))

        m = 1. / np.log2(np.arange(2, view_num + 1))
        m = np.reshape(m, [m.shape[0], 1])

        dcg_i = m * G[2:]
        dcg_i = np.vstack((G[1], dcg_i))
        Av_DCG[j] = np.sum(dcg_i) / NORM_VALUE

        Av_NN[j] = NN
        Av_FT[j] = FT
        Av_ST[j] = ST
    print("NN:", Av_NN.mean())
    print("FT:", Av_FT.mean())
    print("ST:", Av_ST.mean())
    print("E:", Av_E.mean())
    print("DCG:", Av_DCG.mean())

    return Av_NN, Av_FT, Av_ST, Av_E, Av_DCG
