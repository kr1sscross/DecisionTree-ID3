import re
import numpy as np

with open("data/gielda.txt", "r", encoding="utf-8") as f:
    rows = [re.split(r"[,;\s]+", line.strip()) for line in f if line.strip()]

data = np.array(rows, dtype=str, ndmin=2)

xa = data[:, :-1]
d = data[:, -1]

def decision_table(sub_xa=xa, sub_d=d):
    #Conditionals count
    xa_len = sub_xa.shape[1]
    xa_values = []

    for i in range(xa_len):
        val, cnt = np.unique(sub_xa[:, i], return_counts=True)
        xa_value = [i, dict(zip(val, cnt))]
        xa_values.append(xa_value)

    #Decision count
    d_values = np.unique(sub_d, return_counts=True)

    #Decisions for conditionals
    ad = []
    for i in range(xa_len):
        values, numbers = np.unique(sub_xa[:, i], return_counts=True)

        for value in values:
            mask = sub_xa[:, i] == value
            decision = sub_d[mask]
            word, number = np.unique(decision, return_counts=True)
            wn = list(zip(word, number))
            vwn = ((i, value), wn)
            ad.append(vwn)

    return xa_values, d_values, ad

def entropy(dt=None):
    if dt is None:
        dt = decision_table()
    _, d_values, ad = dt

    #Decision entropy
    d_sum = np.sum(d_values[1])
    d_probability = []

    for i in range(len(d_values[0])):
        pd = d_values[1][i] / d_sum
        d_probability.append(pd)

    d_entropy = -sum(p * np.log2(p) for p in d_probability)

    #Decision for conditionals entropy
    ad_count = len(ad)

    #Decision frequency
    ad_frequency = []
    for i in range(0, ad_count):
        ad_decisions = ad[i][1]
        ad_value_count = 0
        for j in ad_decisions:
            ad_decision_count = j[1]
            ad_value_count += ad_decision_count

        ad_value_frequency = [ad[i][0], ad_value_count]
        ad_frequency.append(ad_value_frequency)

    #Decision probability
    ad_probability = []
    for i in range(0, ad_count):
        ad_prob_num = []
        for j in ad[i][1]:
            pd = j[1] / ad_frequency[i][1]
            ad_prob_num.append((j[0], pd))
        ad_probability.append((ad[i][0], ad_prob_num))

    #Decision entropy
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

def information_function(dt=None):
    if dt is None:
        dt = decision_table()
    xa_values, _, _ = dt
    _, ad_entropy = entropy(dt)
    t = np.sum(list(xa_values[0][1].values()))

    #Entropy attach to conditionals
    xa_flat = []
    for i, j in xa_values:
        flat_val = []

        for val, cnt in j.items():
            val_entropy = 0

            for k in ad_entropy:
                if (i, val) == k[0]:
                    val_entropy = k[1]

            flat_val.append((val, cnt, val_entropy))

        xa_flat.append(flat_val)

    #Conditional entropy
    xa_entropy = []
    for i in xa_flat:
        sum_ent = 0
        for j in range(len(i)):
            num = (i[j][1] / t) * i[j][2]
            sum_ent += num
        xa_entropy.append(sum_ent)

    return xa_entropy

def information_gain(dt=None):
    if dt is None:
        dt = decision_table()
    d_entropy, _ = entropy(dt)
    xa_entropy = information_function(dt)

    gain = []
    for i in xa_entropy:
        num = d_entropy - i
        gain.append(num)

    return gain

def information_split(dt=None):
    if dt is None:
        dt = decision_table()
    xa_values, _, _ = dt
    t = np.sum(list(xa_values[0][1].values()))

    #Conditionals prepare
    xa_flat = []

    for i, j in xa_values:
        flat_val = []

        for val, cnt in j.items():
            flat_val.append((val, cnt))

        xa_flat.append(flat_val)

    #Split calculation
    split = []

    for i in xa_flat:
        result = 0
        for j in range(len(i)):
            p = i[j][1] / t
            result -= p * np.log2(p)
        split.append(result)

    return split

def gain_ratio(dt=None):
    if dt is None:
        dt = decision_table()
    gain = information_gain(dt)
    split = information_split(dt)

    ratio = []
    for i in range(len(gain)):
        ratio.append(gain[i] / split[i] if split[i] > 1e-12 else 0)

    return ratio


def decision_tree(sub_xa=xa, sub_d=d, attrs=None):
    if attrs is None:
        attrs = list(range(sub_xa.shape[1]))

    dt = decision_table(sub_xa, sub_d)
    xa_values, d_values, _ = dt
    ds, cnt = d_values

    if len(ds) == 1:
        return str(ds[0])

    if len(attrs) == 0:
        return str(ds[np.argmax(cnt)])

    #Best attribute selection
    ratio = gain_ratio(dt)
    best_attr = int(np.argmax(ratio))

    if ratio[best_attr] <= 1e-9:
        return str(ds[np.argmax(cnt)])

    sel_attr = attrs[best_attr]
    tree = {}

    remaining_attrs = attrs[:best_attr] + attrs[best_attr + 1:]
    reduced_xa = np.delete(sub_xa, best_attr, axis=1)

    #Subtree build
    for value in xa_values[best_attr][1].keys():
        mask = sub_xa[:, best_attr] == value
        tree[str(value)] = decision_tree(
            reduced_xa[mask],
            sub_d[mask],
            remaining_attrs
        )

    return sel_attr, tree

def print_info():
    #Decision entropy
    de, _ = entropy()
    print(f"Info(T) = {de}")

    print()

    #Conditional entropy
    ce = information_function()
    for idx, i in enumerate(ce, start=1):
        print(f"Info(a{idx},T) = {i}")

    print()

    #Gain
    g = information_gain()
    for idx, i in enumerate(g, start=1):
        print(f"Gain(a{idx},T) = {i}")

    print()

    #Split info
    si = information_split()
    for idx, i in enumerate(si, start=1):
        print(f"SplitInfo(a{idx},T) = {i}")

    print()

    #Gain ratio
    gr = gain_ratio()
    for idx, i in enumerate(gr, start=1):
        print(f"GainRatio(a{idx},T) = {i}")

    print()

def print_tree():
    tree = decision_tree()

    #One leaf tree
    if not isinstance(tree, tuple):
        print(f"-> {tree}")
        return

    stack: list[tuple[tuple | str, str, str]] = [(tree, "", "")]

    while stack:
        node, pad, tag = stack.pop()

        #Print fragment
        if not isinstance(node, tuple):
            print(f"{pad}{tag}{node}")
            continue

        #Current decision node
        idx, br = node
        print(f"{pad}{tag}[a{idx + 1}]")

        #LIFO
        items = list(br.items())
        for i in range(len(items) - 1, -1, -1):
            val, sub = items[i]
            is_last = (i == len(items) - 1)
            br_c = "└── " if is_last else "├── "
            n_pad = pad + ("    " if is_last else "│   ")

            if isinstance(sub, tuple):
                stack.append((sub, n_pad, ""))
                stack.append((f"{val}:", pad, br_c))
            else:
                stack.append((f"{val} -> {sub}", pad, br_c))

if __name__ == "__main__":
    print_info()
    print_tree()
