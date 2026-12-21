import time

from task_utils import (
    build_image_tasks,
    build_text_tasks,
    create_vlm,
    run_image_condition,
    run_text_condition,
)
from utils import load_execution_times, save_metadata


def run(args, seeds, prompt, objects, images):
    start_time = time.perf_counter()
    previous_time, object_times, image_times, inference_times = (
        load_execution_times(args)
    )

    if args.condition == "T":
        total_executions = len(seeds) * len(objects)
        tasks = build_text_tasks(args, seeds, objects)
    else:
        total_executions = len(seeds) * len(images)
        tasks = build_image_tasks(args, seeds, objects)

    has_new_results = False
    if tasks:
        vlm = create_vlm(args)
        if args.condition == "T":
            has_new_results = run_text_condition(
                vlm, args, prompt, seeds, objects, images, tasks,
                total_executions, start_time, previous_time, object_times,
                inference_times,
            )
        else:
            has_new_results = run_image_condition(
                vlm, args, prompt, seeds, objects, images, tasks,
                total_executions, start_time, previous_time, object_times,
                image_times, inference_times,
            )

    execution_time = previous_time
    if has_new_results:
        execution_time += time.perf_counter() - start_time

    save_metadata(
        args, seeds, objects, images, total_executions, execution_time,
        object_times, image_times, inference_times, prompt,
    )
