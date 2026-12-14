import numpy as np

data = np.loadtxt("gielda.txt", dtype=str, delimiter=",", ndmin=2)

def decision_table():
    xa = data[:, :-1]
    d = data[:, -1]

    # Conditionals count
    xa_len = xa.shape[1]
    xa_values = []
    for i in range(0, xa_len):
        xa_value = np.unique(xa[:, i], return_counts=True)
        xa_values.append(xa_value)

    # Decision count
    d_values = np.unique(d, return_counts=True)

    # Decisions for conditionals
    ad = []
    for i in range(xa_len):
        values, numbers = np.unique(xa[:, i], return_counts=True)

        for value in values:
            mask = xa[:, i] == value
            decision = d[mask]
            word, number = np.unique(decision, return_counts=True)
            wn = list(zip(word, number))
            vwn = (value, wn)
            ad.append(vwn)

    return xa_values, d_values, ad

def entropy():
    _, d_values, ad = decision_table()

    #Decision entropy
    d_sum = sum(d_values[1])
    d_probability = []

    for i in range(len(d_values[0])):
        pd = d_values[1][i] / d_sum
        d_probability.append(pd)

    d_entropy = -sum(p * np.log2(p) for p in d_probability)

    #Decision for conditionals entropy
    ad_count = len(ad)

    """Decision frequency"""
    ad_frequency = []
    for i in range(0, ad_count):
        ad_decisions = ad[i][1]
        ad_value_count = 0
        for j in ad_decisions:
            ad_decision_count = j[1]
            ad_value_count += ad_decision_count

        ad_value_frequency = [ad[i][0], ad_value_count]
        ad_frequency.append(ad_value_frequency)

    """Decision probability"""
    ad_probability = []
    for i in range(0, ad_count):
        ad_prob_num = []
        for j in ad[i][1]:
            pd = j[1] / ad_frequency[i][1]
            ad_prob_num.append((j[0], pd))
        ad_probability.append((ad[i][0], ad_prob_num))

    """Decision entropy"""
    ad_entropy = []
    for i in range(len(ad_probability)):
        ad_entropy_sum = 0

        for j in ad_probability[i][1]:
            pad = j[1]

            if pad > 0:
                ad_entropy_sum += pad * np.log2(pad)

        ad_entropy_value = -ad_entropy_sum
        ad_entropy.append((ad_probability[i][0], ad_entropy_value))

    return d_entropy, ad_entropy

def information_function():
    xa_values, _, _ = decision_table()
    _, ad_entropy = entropy()
    t = sum(xa_values[0][1])

    """Entropy attach to conditionals"""
    xa_flat = []
    for i in xa_values:
        flat_val = []

        for j in range(len(i[0])):
            val = i[0][j]
            cnt = i[1][j]
            val_entropy = 0

            for k in ad_entropy:
                if val == k[0]:
                    val_entropy = k[1]

            flat_val.append((val, cnt, val_entropy))

        xa_flat.append(flat_val)

    """Conditional entropy"""
    xa_entropy = []
    for i in xa_flat:
        sum_ent = 0
        for j in range(len(i)):
            num = (i[j][1] / t) * i[j][2]
            sum_ent += num
        xa_entropy.append(sum_ent)

    return xa_entropy

def information_gain():
    d_entropy, _ = entropy()
    xa_entropy = information_function()

    gain = []
    for i in xa_entropy:
        num = d_entropy - i
        gain.append(num)

    return gain

def information_split():
    xa_values, _, _ = decision_table()
    t = sum(xa_values[0][1])

    """Conditionals prepare"""
    xa_flat = []

    for i in xa_values:
        flat_val = []

        for j in range(len(i[0])):
            val = i[0][j]
            cnt = i[1][j]

            flat_val.append((val, cnt))

        xa_flat.append(flat_val)

    """Split calculation"""
    split = []

    for i in xa_flat:
        result = 0
        for j in range(len(i)):
            p = i[j][1] / t
            result -= p * np.log2(p)
        split.append(result)

    return split

def gain_ratio():
    gain = information_gain()
    split = information_split()

    ratio = []
    for i in range(len(gain)):
        ratio.append(gain[i] / split[i])

    return ratio
