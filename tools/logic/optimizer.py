import math
import random

from .model import Gate, LogicModel


def _metrics(model, rows):
    if not rows:
        raise ValueError("metrics require a non-empty partition")
    wrong_bits = 0
    exact = 0
    total_bits = len(rows) * len(model.outputs)
    for inputs, expected in rows:
        prediction = model.evaluate(inputs)
        wrong_bits += sum(int(a != b) for a, b in zip(prediction, expected))
        exact += int(tuple(prediction) == tuple(expected))
    bit_error = wrong_bits / total_bits
    vector_accuracy = exact / len(rows)
    return {
        "loss": bit_error,
        "per_bit_error_rate": bit_error,
        "accuracy": vector_accuracy,
        "exact_vector_accuracy": vector_accuracy,
        "samples": len(rows),
        "wrong_bits": wrong_bits,
        "total_bits": total_bits,
    }


def _partition(samples, seed, validation_fraction, holdout_fraction):
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must be between 0 and 1")
    if validation_fraction + holdout_fraction >= 1.0:
        raise ValueError("validation and holdout fractions must sum to less than 1")
    if len(samples) < 3:
        raise ValueError("at least three samples are required for disjoint train/validation/holdout partitions")
    order = list(range(len(samples)))
    random.Random(seed).shuffle(order)
    n_holdout = max(1, int(round(len(samples) * holdout_fraction)))
    n_validation = max(1, int(round(len(samples) * validation_fraction)))
    if n_holdout + n_validation >= len(samples):
        raise ValueError("dataset is too small for the requested disjoint partitions")
    holdout_ids = set(order[:n_holdout])
    validation_ids = set(order[n_holdout:n_holdout + n_validation])
    train_ids = set(order[n_holdout + n_validation:])
    if (train_ids & validation_ids) or (train_ids & holdout_ids) or (validation_ids & holdout_ids):
        raise AssertionError("internal partition overlap")
    return (
        [samples[i] for i in sorted(train_ids)],
        [samples[i] for i in sorted(validation_ids)],
        [samples[i] for i in sorted(holdout_ids)],
    )


def _choose_primary_refs(train_rows, input_count):
    """Choose the smallest conflict-free primary-input projection using train data only."""
    candidates = []
    for index in range(input_count):
        candidates.append((index, index, index))
    if input_count >= 2:
        candidates.extend(((0, 1, 0), (0, 1, 1)))
    if input_count >= 3:
        candidates.extend(((0, 2, 0), (0, 2, 2), (1, 2, 1), (1, 2, 2), (0, 1, 2)))
    for refs in candidates:
        observed = {}
        consistent = True
        for inputs, expected in train_rows:
            a, b, c = (inputs[index] for index in refs)
            key = a | (b << 1) | (c << 2)
            value = tuple(expected)
            if key in observed and observed[key] != value:
                consistent = False
                break
            observed[key] = value
        if consistent:
            return refs
    return tuple(range(min(3, input_count))) if input_count == 3 else (0, 1, 0)


def fit(dataset, seed=42, validation_fraction=0.2, holdout_fraction=0.2,
        epochs=100, batch_size=32, hidden_gates=0, patience=15):
    """Fit a fixed-topology LUT3 DAG using mini-batch coordinate descent.

    Every batch evaluates both values of each truth-table bit against every
    sample in that batch. Validation selects/restores the checkpoint and drives
    early stopping. Holdout samples are not accessed until optimization and
    checkpoint restoration are complete. This is a local, discrete optimizer;
    it is neither gradient descent nor a global topology search.
    """
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(hidden_gates) is not int or not 0 <= hidden_gates <= 128:
        raise ValueError("hidden_gates must be between 0 and 128")
    if type(patience) is not int or patience < 1:
        raise ValueError("patience must be a positive integer")

    samples = list(dataset["samples"])
    if not samples:
        raise ValueError("training dataset is empty")
    train_rows, validation_rows, holdout_rows = _partition(
        samples, seed, validation_fraction, holdout_fraction
    )
    rng = random.Random(seed ^ 0xDC01)
    input_count = dataset["input_width"]
    output_count = dataset["output_width"]
    gates = []
    for i in range(hidden_gates + output_count):
        limit = input_count + i
        if i >= hidden_gates:
            if hidden_gates:
                refs = (0, 1, input_count) if input_count >= 2 else (0, 0, input_count)
            else:
                refs = _choose_primary_refs(train_rows, input_count)
        else:
            refs = tuple(rng.randrange(limit) for _ in range(3))
        gates.append(Gate(rng.randrange(256), refs))
    outputs = [input_count + hidden_gates + i for i in range(output_count)]
    model = LogicModel(input_count, gates, outputs)
    model.validate()

    best_checkpoint = tuple(g.truth_table for g in model.gates)
    best_validation_loss = math.inf
    best_epoch = 0
    stale_epochs = 0
    history = []
    rng = random.Random(seed)

    for epoch in range(1, epochs + 1):
        shuffled = list(train_rows)
        rng.shuffle(shuffled)
        batch_count = 0
        samples_processed = 0
        for offset in range(0, len(shuffled), batch_size):
            batch = shuffled[offset:offset + batch_size]
            if not batch:
                continue
            batch_count += 1
            samples_processed += len(batch)
            for gate_index in range(len(model.gates)):
                gate = model.gates[gate_index]
                current = gate.truth_table
                current_loss = _metrics(model, batch)["loss"]
                for bit in range(8):
                    # Apply each accepted coordinate update immediately so
                    # later coordinates are evaluated against the new table.
                    candidate = current ^ (1 << bit)
                    model.gates[gate_index] = Gate(candidate, gate.inputs)
                    candidate_loss = _metrics(model, batch)["loss"]
                    if candidate_loss < current_loss:
                        current = candidate
                        current_loss = candidate_loss
                    else:
                        model.gates[gate_index] = Gate(current, gate.inputs)

        if samples_processed != len(train_rows):
            raise AssertionError("epoch did not process every training sample")
        train_metrics = _metrics(model, train_rows)
        validation_metrics = _metrics(model, validation_rows)
        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
            "gates": len(model.gates),
            "parameters": len(model.gates) * 8,
            "batches": batch_count,
            "samples_processed": samples_processed,
        })
        score = validation_metrics["loss"]
        if score < best_validation_loss:
            best_validation_loss = score
            best_checkpoint = tuple(g.truth_table for g in model.gates)
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.gates = [
        Gate(table, gate.inputs)
        for table, gate in zip(best_checkpoint, model.gates)
    ]
    model.validate()
    final_train = _metrics(model, train_rows)
    final_validation = _metrics(model, validation_rows)
    # Holdout is deliberately evaluated only after the selected checkpoint is restored.
    final_holdout = _metrics(model, holdout_rows)
    history[-1]["final"] = {
        "train": final_train,
        "validation": final_validation,
        "holdout": final_holdout,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "checkpoint_restored": True,
        "partition_sizes": {
            "train": len(train_rows),
            "validation": len(validation_rows),
            "holdout": len(holdout_rows),
        },
    }
    return model, history
