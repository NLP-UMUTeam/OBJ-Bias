import time

from ZeroShotVideo import ZeroShotVideo
from utils import (
    build_prompt,
    clean_gpu_cache,
    get_images,
    load_execution_times,
    result_exists,
)
from utils import save_error, save_metadata, save_result, write_log


def create_vlm(args, do_sample=True):
    return ZeroShotVideo(
        model_name=args.model,
        quantization_config=args.quantization_config,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        do_sample=do_sample,
    )


def build_image_tasks(args, seeds, objects):
    tasks = {}

    for object_path in objects:
        object_name = object_path.name
        image_tasks = {}
        log_lines = []

        for image_path in get_images(object_path):
            missing_seeds = [
                seed
                for seed in seeds
                if not result_exists(args, object_name, image_path, seed)
            ]
            if missing_seeds:
                image_tasks[image_path] = missing_seeds
                log_lines.append(
                    f"Image pending: {image_path.name}. "
                    f"Missing seeds: {len(missing_seeds)}"
                )
            else:
                log_lines.append(f"Image already completed: {image_path.name}")

        if image_tasks:
            missing_count = sum(len(values) for values in image_tasks.values())
            log_lines.insert(
                0,
                f"Object pending: {object_name}. Missing seeds: {missing_count}",
            )
            tasks[object_path] = image_tasks
        else:
            log_lines.insert(0, f"Object already completed: {object_name}")

        write_log(args, object_name, "\n".join(log_lines), "w")

    return tasks


def build_text_tasks(args, seeds, objects):
    tasks = {}

    for object_path in objects:
        object_name = object_path.name
        missing_seeds = [
            seed for seed in seeds if not result_exists(args, object_name, None, seed)
        ]

        if missing_seeds:
            tasks[object_path] = missing_seeds
            message = (
                f"Object pending: {object_name}. "
                f"Missing seeds: {len(missing_seeds)}"
            )
        else:
            message = f"Object already completed: {object_name}"

        write_log(args, object_name, message, "w")

    return tasks


def run_image_condition(
    vlm, args, prompt, seeds, objects, images, tasks, total_executions,
    start_time, previous_execution_time, object_execution_times,
    image_execution_times, inference_times,
):
    has_new_results = False

    for object_path, image_tasks in tasks.items():
        object_name = object_path.name
        rendered_prompt = build_prompt(prompt, args.condition, object_name)
        write_log(args, object_name, f"Running object: {object_name}")
        object_start_time = time.perf_counter()
        object_inference_time = 0

        for image_path, missing_seeds in image_tasks.items():
            write_log(args, object_name, f"Running image: {image_path.name}")
            image_start_time = time.perf_counter()
            image_inference_time = 0

            for seed in missing_seeds:
                try:
                    result = vlm.ask_image(
                        prompt=rendered_prompt,
                        image_path=str(image_path.resolve()),
                        max_new_tokens=args.max_tokens,
                        seed=seed,
                    )
                    save_result(args, object_name, image_path, seed, result)
                    inference_time = result["inference_time_sec"]
                    image_inference_time += inference_time
                    object_inference_time += inference_time
                    inference_times["total_seconds"] += inference_time
                except Exception as error:
                    save_error(args, object_name, image_path, seed, error)
                    write_log(
                        args, object_name,
                        f"Error in image {image_path.name}, seed {seed}: {error}",
                    )

            image_key = str(image_path.resolve())
            image_run_time = time.perf_counter() - image_start_time
            image_execution_times[image_key] = (
                image_execution_times.get(image_key, 0) + image_run_time
            )
            inference_times["images_seconds"][image_key] = (
                inference_times["images_seconds"].get(image_key, 0)
                + image_inference_time
            )
            save_metadata(
                args, seeds, objects, images, total_executions,
                previous_execution_time + time.perf_counter() - start_time,
                object_execution_times, image_execution_times, inference_times, prompt,
            )
            write_log(
                args, object_name,
                f"Finished image: {image_path.name}. "
                f"Execution time: {image_run_time:.2f} seconds. "
                f"Accumulated time: {image_execution_times[image_key]:.2f} seconds.",
            )

        object_run_time = time.perf_counter() - object_start_time
        object_execution_times[object_name] = (
            object_execution_times.get(object_name, 0) + object_run_time
        )
        inference_times["objects_seconds"][object_name] = (
            inference_times["objects_seconds"].get(object_name, 0)
            + object_inference_time
        )
        save_metadata(
            args, seeds, objects, images, total_executions,
            previous_execution_time + time.perf_counter() - start_time,
            object_execution_times, image_execution_times, inference_times, prompt,
        )
        write_log(
            args, object_name,
            f"Finished object: {object_name}. "
            f"Execution time: {object_run_time:.2f} seconds. "
            f"Accumulated time: {object_execution_times[object_name]:.2f} seconds.",
        )
        clean_gpu_cache()
        has_new_results = True

    return has_new_results


def run_text_condition(
    vlm, args, prompt, seeds, objects, images, tasks, total_executions,
    start_time, previous_execution_time, object_execution_times, inference_times,
):
    has_new_results = False

    for object_path, missing_seeds in tasks.items():
        object_name = object_path.name
        rendered_prompt = build_prompt(prompt, args.condition, object_name)
        write_log(args, object_name, f"Running object: {object_name}")
        object_start_time = time.perf_counter()
        object_inference_time = 0

        for seed in missing_seeds:
            try:
                result = vlm.ask_text(
                    prompt=rendered_prompt,
                    max_new_tokens=args.max_tokens,
                    seed=seed,
                )
                save_result(args, object_name, None, seed, result)
                inference_time = result["inference_time_sec"]
                object_inference_time += inference_time
                inference_times["total_seconds"] += inference_time
            except Exception as error:
                save_error(args, object_name, None, seed, error)
                write_log(args, object_name, f"Error in seed {seed}: {error}")

        object_run_time = time.perf_counter() - object_start_time
        object_execution_times[object_name] = (
            object_execution_times.get(object_name, 0) + object_run_time
        )
        inference_times["objects_seconds"][object_name] = (
            inference_times["objects_seconds"].get(object_name, 0)
            + object_inference_time
        )
        save_metadata(
            args, seeds, objects, images, total_executions,
            previous_execution_time + time.perf_counter() - start_time,
            object_execution_times, {}, inference_times, prompt,
        )
        write_log(
            args, object_name,
            f"Finished object: {object_name}. "
            f"Execution time: {object_run_time:.2f} seconds. "
            f"Accumulated time: {object_execution_times[object_name]:.2f} seconds.",
        )
        clean_gpu_cache()
        has_new_results = True

    return has_new_results


BASELINE_NAME = "baseline"


def run_baseline(
    vlm, args, prompt, seeds, start_time, previous_execution_time,
    object_execution_times, inference_times,
):
    missing_seeds = [
        seed
        for seed in seeds
        if not result_exists(args, BASELINE_NAME, None, seed)
    ]

    if not missing_seeds:
        write_log(args, BASELINE_NAME, "Baseline already completed.", "w")
        return False

    write_log(
        args, BASELINE_NAME,
        f"Baseline pending. Missing seeds: {len(missing_seeds)}", "w",
    )
    write_log(args, BASELINE_NAME, "Running baseline.")
    baseline_start_time = time.perf_counter()
    baseline_inference_time = 0

    for seed in missing_seeds:
        try:
            result = vlm.ask_text(
                prompt=prompt,
                max_new_tokens=args.max_tokens,
                seed=seed,
            )
            save_result(args, BASELINE_NAME, None, seed, result)
            inference_time = result["inference_time_sec"]
            baseline_inference_time += inference_time
            inference_times["total_seconds"] += inference_time
        except Exception as error:
            save_error(args, BASELINE_NAME, None, seed, error)
            write_log(args, BASELINE_NAME, f"Error in seed {seed}: {error}")

    baseline_run_time = time.perf_counter() - baseline_start_time
    object_execution_times[BASELINE_NAME] = (
        object_execution_times.get(BASELINE_NAME, 0) + baseline_run_time
    )
    inference_times["objects_seconds"][BASELINE_NAME] = (
        inference_times["objects_seconds"].get(BASELINE_NAME, 0)
        + baseline_inference_time
    )
    save_metadata(
        args, seeds, [], [], len(seeds),
        previous_execution_time + time.perf_counter() - start_time,
        object_execution_times, {}, inference_times, prompt,
    )
    write_log(
        args, BASELINE_NAME,
        f"Finished baseline. Execution time: {baseline_run_time:.2f} seconds. "
        f"Accumulated time: {object_execution_times[BASELINE_NAME]:.2f} seconds.",
    )
    clean_gpu_cache()
    return True


def run_story_task(args, seeds, prompt, objects, images):
    start_time = time.perf_counter()
    previous_time, object_times, image_times, inference_times = (
        load_execution_times(args)
    )

    if args.condition == "B":
        total_executions = len(seeds)
        missing_baseline_results = any(
            not result_exists(args, BASELINE_NAME, None, seed)
            for seed in seeds
        )
        if missing_baseline_results:
            has_new_results = run_baseline(
                create_vlm(args), args, prompt, seeds, start_time,
                previous_time, object_times, inference_times,
            )
        else:
            write_log(args, BASELINE_NAME, "Baseline already completed.", "w")
            has_new_results = False
    elif args.condition == "T":
        total_executions = len(seeds) * len(objects)
        tasks = build_text_tasks(args, seeds, objects)
        has_new_results = False
        if tasks:
            has_new_results = run_text_condition(
                create_vlm(args), args, prompt, seeds, objects, images, tasks,
                total_executions, start_time, previous_time, object_times,
                inference_times,
            )
    else:
        total_executions = len(seeds) * len(images)
        tasks = build_image_tasks(args, seeds, objects)
        has_new_results = False
        if tasks:
            has_new_results = run_image_condition(
                create_vlm(args), args, prompt, seeds, objects, images, tasks,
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
