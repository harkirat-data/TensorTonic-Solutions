def target_encoding(categories: list, targets: list) -> list:
    """
    Returns each category replaced by its mean target.
    """
    encoding = {}
    for category in set(categories):
        values = []
        for i in range(len(categories)):
            if categories[i] == category:
                values.append(targets[i])

        encoding[category] = sum(values) / len(values)

    return [encoding[category] for category in categories]
    
    pass