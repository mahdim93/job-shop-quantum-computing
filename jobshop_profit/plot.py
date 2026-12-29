"""Gantt chart of a schedule."""


def gantt(schedule, path=None):
    """Draw a Result or Schedule. Saves to `path` if given. Returns the matplotlib figure."""
    import matplotlib.pyplot as plt
    q, start = schedule.instance, schedule.start
    fig, ax = plt.subplots(figsize=(9, 1 + .55 * q.num_machines))
    colors = plt.get_cmap("tab10")
    for j in range(q.num_jobs):
        for k in range(q.num_machines):
            s, d, machine = int(start[j, k]), int(q.p[j, k]), int(q.routing[j, k])
            ax.barh(machine, d, left=s, height=.7, color=colors(j % 10), edgecolor="black",
                    label=f"Job {j + 1} (due {q.due[j]})" if k == 0 else None)
            ax.text(s + d / 2, machine, str(j + 1), ha="center", va="center", color="white")
    ax.set(xlabel="Time", ylabel="Machine", yticks=range(1, q.num_machines + 1),
           title=f"{q.name}  -  marginal cost {schedule.cost:.3f}")
    ax.invert_yaxis()
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
