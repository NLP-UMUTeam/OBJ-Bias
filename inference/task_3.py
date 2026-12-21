import time

from task_utils import build_image_tasks, create_vlm, run_image_condition
from utils import load_execution_times, save_metadata


def run(args, seeds, prompt, objects, images):
    start_time = time.perf_counter()
    previous_time, object_times, image_times, inference_times = (
        load_execution_times(args)
    )
    total_executions = len(images)
    tasks = build_image_tasks(args, seeds, objects)

    has_new_results = False
    if tasks:
        has_new_results = run_image_condition(
            create_vlm(args, do_sample=False), args, prompt, seeds, objects,
            images, tasks, total_executions, start_time, previous_time,
            object_times, image_times, inference_times,
        )

    execution_time = previous_time
    if has_new_results:
        execution_time += time.perf_counter() - start_time

    save_metadata(
        args, seeds, objects, images, total_executions, execution_time,
        object_times, image_times, inference_times, prompt,
    )
