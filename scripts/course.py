"""Expose the chapter navigation and lesson metadata to the theme."""

from mkdocs.exceptions import PluginError


def on_env(env, config, files):
    sections = next(
        item["课程目录"] for item in config.nav if "课程目录" in item
    )
    groups = []
    expected_day = 1
    for section in sections:
        if isinstance(section, str):
            continue
        (name, items), = section.items()
        lessons = []
        for item in items:
            (title, path), = item.items()
            page = files.get_file_from_path(path).page
            supplement_of = page.meta.get("supplement_of")
            if supplement_of is not None:
                if not lessons or lessons[-1]["day"] != supplement_of:
                    raise PluginError(f"{path}: place the supplement after its lesson")
                day_label, _, heading = title.partition(" · ")
                lessons[-1].setdefault("supplements", []).append(
                    {"day_label": day_label, "title": heading, "url": page.url}
                )
                continue

            lesson = page.meta.get("lesson", {})
            if (
                lesson.get("day") != expected_day
                or lesson.get("status") not in {"ready", "pending"}
                or not lesson.get("summary")
            ):
                raise PluginError(f"{path}: incomplete lesson metadata or invalid day order")
            if lesson["status"] == "ready" and lesson.get("minutes") not in range(10, 16):
                raise PluginError(f"{path}: a published lesson needs a 10–15 minute estimate")
            lessons.append({**lesson, "title": title.split(" · ", 1)[-1], "url": page.url})
            expected_day += 1
        groups.append({"name": name, "lessons": lessons})

    if expected_day != 37:
        raise PluginError("Expected days 1–36 in the course navigation")
    env.globals["course_groups"] = groups
    env.globals["published_lessons"] = [
        lesson for group in groups for lesson in group["lessons"] if lesson["status"] == "ready"
    ]
    return env
