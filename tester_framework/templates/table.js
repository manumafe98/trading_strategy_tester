const textOrder = new Intl.Collator("en");
const numberInText = /((?:(?<!\w)-)?\d+(?:\.\d+)?)/;

function naturalParts(text) {
  return text.split(numberInText).map((part, index) => index % 2 ? Number(part) : part);
}

function compareParts(left, right) {
  const shared = Math.min(left.length, right.length);
  for (let index = 0; index < shared; index += 1) {
    const difference = index % 2 ? left[index] - right[index] : textOrder.compare(left[index], right[index]);
    if (difference) return difference;
  }
  return left.length - right.length;
}

function sortKey(cell, isText) {
  const value = cell.dataset.sortValue;
  if (!value) return null;
  return isText ? naturalParts(value) : Number(value);
}

function compareKeys(left, right, descending) {
  if (left === null || right === null) return (left === null) - (right === null);
  const difference = Array.isArray(left) ? compareParts(left, right) : left - right;
  return descending ? -difference : difference;
}

function sortRows(table, originalOrder) {
  const header = table.querySelector("th[aria-sort]:not([aria-sort='none'])");
  if (!header) return;
  const descending = header.getAttribute("aria-sort") === "descending";
  const isText = header.dataset.sortType === "text";
  for (const body of table.tBodies) {
    const sorted = Array.from(body.rows).filter(row => !row.classList.contains("group-heading"))
      .map(row => ({ row, key: sortKey(row.cells[header.cellIndex], isText) }));
    sorted.sort((left, right) =>
      compareKeys(left.key, right.key, descending) || originalOrder.get(left.row) - originalOrder.get(right.row));
    body.append(...sorted.map(item => item.row));
  }
}

function enableSorting(frame, table) {
  const headers = Array.from(table.querySelectorAll("th[aria-sort]"));
  if (!headers.length) return;
  const originalOrder = new Map(Array.from(table.rows, (row, index) => [row, index]));
  const status = document.createElement("div");
  status.className = "table-status";
  status.setAttribute("role", "status");
  frame.append(status);
  for (const header of headers) {
    const button = header.querySelector("button");
    button.addEventListener("click", () => {
      const current = header.getAttribute("aria-sort");
      const reversed = current === "ascending" ? "descending" : "ascending";
      const order = current === "none" ? header.dataset.firstSort ?? "descending" : reversed;
      for (const item of headers) item.setAttribute("aria-sort", item === header ? order : "none");
      sortRows(table, originalOrder);
      status.textContent = `Sorted by ${button.textContent}, ${order}`;
    });
  }
}

function enableColumnsSwitch(frame, table) {
  const buttons = frame.querySelectorAll("[data-switch='columns'] button");
  for (const button of buttons) {
    button.addEventListener("click", () => {
      table.dataset.columns = button.value;
      for (const item of buttons) item.setAttribute("aria-pressed", item === button);
    });
  }
}

function enableTopScrollbar(frame, box, table) {
  const scrollbar = document.createElement("div");
  const range = document.createElement("div");
  scrollbar.className = "table-scrollbar";
  scrollbar.tabIndex = -1;
  scrollbar.setAttribute("aria-hidden", "true");
  scrollbar.append(range);
  box.before(scrollbar);

  const followed = new Map();
  const follow = (leader, follower) => leader.addEventListener("scroll", () => {
    const isEcho = followed.get(leader) === leader.scrollLeft;
    followed.delete(leader);
    if (isEcho || follower.scrollLeft === leader.scrollLeft) return;
    follower.scrollLeft = leader.scrollLeft;
    followed.set(follower, follower.scrollLeft);
  });
  follow(scrollbar, box);
  follow(box, scrollbar);

  const fit = () => {
    scrollbar.hidden = box.scrollWidth <= box.clientWidth;
    range.style.width = `${scrollbar.clientWidth + box.scrollWidth - box.clientWidth}px`;
    scrollbar.scrollLeft = box.scrollLeft;
  };
  const observer = new ResizeObserver(() => requestAnimationFrame(fit));
  observer.observe(box);
  observer.observe(table);
}

function shareLayout(box, table) {
  const header = table.tHead.rows[0];
  const pinned = Array.from(header.querySelectorAll(".pinned"));
  const measure = () => {
    const sizes = { "--header-height": header.offsetHeight, "--box-width": box.clientWidth };
    let left = 0;
    for (const cell of pinned) {
      sizes[`--pinned-left-${cell.cellIndex + 1}`] = left;
      left += cell.getBoundingClientRect().width;
    }
    for (const [name, size] of Object.entries(sizes)) {
      const value = `${size}px`;
      if (table.style.getPropertyValue(name) !== value) table.style.setProperty(name, value);
    }
  };
  const observer = new ResizeObserver(() => requestAnimationFrame(measure));
  for (const item of [box, header, ...pinned]) observer.observe(item);
}

for (const frame of document.querySelectorAll(".table-frame")) {
  const box = frame.querySelector(".table-box");
  const table = box.querySelector("table");
  enableTopScrollbar(frame, box, table);
  shareLayout(box, table);
  enableSorting(frame, table);
  enableColumnsSwitch(frame, table);
}
