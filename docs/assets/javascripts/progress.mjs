const storagePrefix = "fun-search:completed:v1:";

function readProgress() {
  const completed = new Set();
  try {
    for (let index = 0; index < localStorage.length; index += 1) {
      const key = localStorage.key(index);
      if (key?.startsWith(storagePrefix) && localStorage.getItem(key) === "1") {
        completed.add(Number(key.slice(storagePrefix.length)));
      }
    }
  } catch {
    return new Set();
  }
  return completed;
}

export function initProgress() {
  const summary = document.querySelector("[data-progress-summary]");
  const lesson = document.querySelector("[data-complete-lesson]");
  const links = [...document.querySelectorAll("[data-lesson-state]")];
  const next = document.querySelector("[data-next-lesson]");
  if (!summary && !lesson && !links.length) {
    return;
  }

  const day = Number(lesson?.dataset.completeLesson);
  const model = document.querySelector("[data-progress-lessons]");
  const published = model ? [...model.content.querySelectorAll("a")] : [];
  let completed = readProgress();

  function update() {
    links.forEach(label => { label.hidden = !completed.has(Number(label.dataset.lessonState)); });
    if (lesson) {
      lesson.checked = completed.has(day);
    }
    if (summary) {
      const choices = published.filter(link => !completed.has(Number(link.dataset.day)));
      const count = published.length - choices.length;
      summary.querySelector("progress").value = count;
      summary.querySelector("[data-progress-count]").textContent = count + " / " + published.length + " 节";
      if (next && choices.length) {
        next.href = choices[0].href;
        next.textContent = count
          ? "继续 Day " + choices[0].dataset.day
          : "从 Day " + choices[0].dataset.day + " 开始";
      } else if (next) {
        next.href = next.dataset.directory;
        next.textContent = "查看课程目录";
      }
    }
  }

  if (lesson) {
    lesson.disabled = false;
    lesson.addEventListener("change", () => {
      const status = document.querySelector("[data-progress-status]");
      try {
        const key = storagePrefix + day;
        if (lesson.checked) {
          localStorage.setItem(key, "1");
        } else {
          localStorage.removeItem(key);
        }
        status.textContent = lesson.checked ? "已保存到此浏览器。" : "已取消本课的完成标记。";
      } catch {
        status.textContent = "此浏览器暂时无法保存学习进度。";
      }
      completed = readProgress();
      update();
    });
  }
  window.addEventListener("storage", event => {
    if (event.key === null || event.key.startsWith(storagePrefix)) {
      completed = readProgress();
      update();
    }
  });
  update();
}
