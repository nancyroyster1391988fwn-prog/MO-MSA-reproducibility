"""Shared unique-evaluation budget and external reporting archive."""
from .algorithms import environmental_selection, trim_archive


class _BudgetComplete(Exception):
    pass


class _SearchStalled(Exception):
    pass


def run_unique_budget(optimizer,limit):
    """Stop at limit expensive evaluations or audited proposal-cap stagnation.

    Cache hits are free but proposal count is audited. Final reporting archive
    is built from all evaluated solutions for EVERY algorithm. Breeding rules
    and native internal archives remain those of each algorithm.
    """
    if limit<optimizer.pop_size:
        raise ValueError('Unique budget must cover initialization')
    optimizer.unique_limit=limit
    optimizer.budget_status='running'
    original=optimizer.evaluate

    def evaluate(genes):
        if optimizer.proposal_count>=50*limit:
            raise _SearchStalled
        result=original(genes)
        if len(optimizer.cache)==limit:
            raise _BudgetComplete
        return result

    optimizer.evaluate=evaluate
    try:
        from .pymoo_baselines import PymooBaseline
        from .domain_baselines import SetMOGWOMultiobjective
        if isinstance(optimizer,(PymooBaseline,SetMOGWOMultiobjective)):
            optimizer.run()
        else:
            population=optimizer.initialize()
            optimizer.archive=trim_archive(population,optimizer.archive_size)
            while True:
                offspring=optimizer.evolve(population)
                population=environmental_selection(population+offspring,optimizer.pop_size)
                optimizer.archive=trim_archive(optimizer.archive+population,optimizer.archive_size)
                if len(population)<optimizer.pop_size:
                    extras=[c for c in offspring if all(c is not x for x in population)]
                    population+=extras[:optimizer.pop_size-len(population)]
    except _BudgetComplete:
        optimizer.budget_status='complete'
    except _SearchStalled:
        optimizer.budget_status='stalled_proposal_cap'
    finally:
        optimizer.evaluate=original
    if len(optimizer.cache)!=limit and optimizer.budget_status!='stalled_proposal_cap':
        raise RuntimeError(f'Incomplete unique budget: {len(optimizer.cache)}/{limit}')
    return trim_archive(list(optimizer.cache.values()),optimizer.archive_size)
