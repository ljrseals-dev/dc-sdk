import random
from .model import Gate, LogicModel


def _metrics(model, rows):
    if not rows:
        return {"loss": 0.0, "accuracy": 1.0}
    wrong_bits = 0
    exact = 0
    total_bits = len(rows) * len(model.outputs)
    for x, y in rows:
        prediction = model.evaluate(x)
        wrong_bits += sum(int(a != b) for a, b in zip(prediction, y))
        exact += int(tuple(prediction) == tuple(y))
    return {
        "loss": wrong_bits / total_bits,
        "accuracy": exact / len(rows),
    }


def fit(dataset, seed=42, validation_fraction=0.0, epochs=100,
        batch_size=32, hidden_gates=0, patience=15):
    """Train a fixed-topology LUT3 DAG with seeded mini-batch coordinate descent.

    Each batch performs real parameter updates: each of the eight truth-table
    bits of each gate is tested in both states against that batch. Gate input
    references form a topological DAG; hidden gates can feed later gates and
    multiple outputs can share them. The topology is seeded and bounded; this
    optimizer does not claim a globally optimal topology search.
    """
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(hidden_gates) is not int or not 0 <= hidden_gates <= 128:
        raise ValueError("hidden_gates must be between 0 and 128")
    if type(patience) is not int or patience < 1:
        raise ValueError("patience must be a positive integer")

    rng = random.Random(seed)
    samples = list(dataset["samples"])
    if not samples:
        raise ValueError("training dataset is empty")
    order = list(range(len(samples)))
    rng.shuffle(order)
    n_validation = 0
    if len(samples) > 1 and validation_fraction:
        n_validation = max(1, min(len(samples) - 1,
                                  round(len(samples) * validation_fraction)))
    validation_ids = set(order[:n_validation])
    train_rows = [row for i, row in enumerate(samples) if i not in validation_ids]
    validation_rows = [row for i, row in enumerate(samples) if i in validation_ids]
    if not validation_rows:
        validation_rows = train_rows

    input_count = dataset["input_width"]
    output_count = dataset["output_width"]
    gate_count = hidden_gates + output_count
    gates = []
    for i in range(gate_count):
        limit = input_count + i
        # The output stage sees the complete primary-input tuple as one
        # candidate, while hidden gates use seeded references to earlier nodes.
        if i >= hidden_gates and hidden_gates and input_count >= 2:
            # Output gates consume a shared hidden node and primary inputs.
            refs = (0, 1, input_count)
        elif i >= hidden_gates and input_count >= 3:
            refs = (0, 1, 2)
        else:
            refs = tuple(rng.randrange(limit) for _ in range(3))
        gates.append(Gate(rng.randrange(256), refs))
    outputs = [input_count + hidden_gates + i for i in range(output_count)]
    model = LogicModel(input_count, gates, outputs)
    model.validate()

    best_tables = [g.truth_table for g in gates]
    best_loss = _metrics(model, validation_rows)["loss"]
    best_epoch = 0
    stale_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        shuffled = list(train_rows)
        rng.shuffle(shuffled)
        batches = 0
        for offset in range(0, len(shuffled), batch_size):
            batch = shuffled[offset:offset + batch_size]
            batches += 1
            for gate_index, gate in enumerate(model.gates):
                current = gate.truth_table
                best_local = current
                best_batch_loss = _metrics(model, batch)["loss"]
                for bit in range(8):
                    candidate = current ^ (1 << bit)
                    model.gates[gate_index] = Gate(candidate, gate.inputs)
                    score = _metrics(model, batch)["loss"]
                    if (score, candidate) < (best_batch_loss, best_local):
                        best_batch_loss, best_local = score, candidate
                model.gates[gate_index] = Gate(best_local, gate.inputs)

        train_metrics = _metrics(model, train_rows)
        validation_metrics = _metrics(model, validation_rows)
        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
            "gates": len(model.gates),
            "parameters": len(model.gates) * 11,
            "batches": batches,
        })
        score = validation_metrics["loss"]
        if score < best_loss:
            best_loss = score
            best_tables = [g.truth_table for g in model.gates]
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.gates = [
        Gate(table, gate.inputs)
        for table, gate in zip(best_tables, model.gates)
    ]
    model.validate()
    return model, history
