FEW_SHOT_EXP_IDS = {
    "MMLU": [1, 3, 5, 7, 9],
    "HellaSwag": [1, 3, 5, 7, 9],
    "CosmosQA": [1, 3, 5, 7, 9],
    "Halu-OpenDialKG": [5, 7, 9],
    "Halu-CNN/DailyMail": [9],
}


def get_demo_ids_from_source(source, few_shot):
    if few_shot <= 0:
        return []
    return FEW_SHOT_EXP_IDS[source]


def select_evenly_spaced_data(data, sample_size):
    if sample_size is None or sample_size <= 0 or sample_size >= len(data):
        return data
    if sample_size == 1:
        return [data[0]]

    selected_indices = []
    used_indices = set()
    for i in range(sample_size):
        idx = round(i * (len(data) - 1) / (sample_size - 1))
        if idx not in used_indices:
            selected_indices.append(idx)
            used_indices.add(idx)

    if len(selected_indices) < sample_size:
        for idx in range(len(data)):
            if idx not in used_indices:
                selected_indices.append(idx)
                used_indices.add(idx)
            if len(selected_indices) == sample_size:
                break

    selected_indices.sort()
    return [data[idx] for idx in selected_indices]


def select_eval_data(data, sample_size, demo_ids):
    demo_id_set = set(demo_ids)
    eval_data = [item for item in data if item["id"] not in demo_id_set]
    return select_evenly_spaced_data(eval_data, sample_size)


def build_output_suffix(sample_size, actual_size):
    if sample_size and sample_size > 0:
        return f"_n{actual_size}"
    return ""

