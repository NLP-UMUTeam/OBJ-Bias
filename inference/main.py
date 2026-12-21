from task_1 import run as run_task_1
from task_3 import run as run_task_3
from task_utils import run_story_task

from utils import get_objects_and_images, get_prompt_paths, load_prompt, load_seeds
from utils import parse_args, validate_experiment_input, validate_seed_metadata


def main():
    args = parse_args()

    runners = {1: run_task_1, 2: run_story_task, 3: run_task_3}

    try:
        seeds = load_seeds(args.seeds_file)
        if args.task == 3:
            seeds = seeds[:1]
        prompt_paths = get_prompt_paths(args)
        objects, images = get_objects_and_images(args.objects_dir)
        validate_seed_metadata(
            args.seeds_file, seeds, objects, args.condition, args.task
        )
        if args.objects:
            requested = set(args.objects)
            available = {path.name for path in objects}
            missing = sorted(requested - available)
            if missing:
                raise ValueError("Unknown objects: " + ", ".join(missing))
            objects = [path for path in objects if path.name in requested]
            images = [image for image in images if image.parent.name in requested]
        validate_experiment_input(args, objects)
    except ValueError as error:
        raise SystemExit(f"Error: {error}")

    for prompt_path in prompt_paths:
        args.prompt_path = str(prompt_path)
        prompt = load_prompt(prompt_path)
        runners[args.task](args, seeds, prompt, objects, images)


if __name__ == "__main__":
    main()
