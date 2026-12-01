const filterBar = document.getElementById("filter-bar");
if (filterBar) {
  const inputs = Array.from(filterBar.querySelectorAll("input[data-filter-key]"));
  const menus = Array.from(filterBar.querySelectorAll(".filter-menu"));
  const listKeys = new Set(menus.filter(menu => "filterList" in menu.dataset).map(menu => menu.dataset.filterMenu));
  const matchCount = document.getElementById("filter-match-count");
  const applyFilters = () => {
    const selected = new Map();
    for (const input of inputs) {
      if (!selected.has(input.dataset.filterKey)) selected.set(input.dataset.filterKey, new Set());
      if (input.checked) selected.get(input.dataset.filterKey).add(input.value);
    }
    let matches = 0;
    for (const row of rows) {
      let visible = true;
      for (const [key, values] of selected) {
        const text = row.getAttribute("data-" + key);
        const rowValues = listKeys.has(key) ? text.split(",") : [text];
        if (!rowValues.some(value => values.has(value))) {
          visible = false;
          break;
        }
      }
      row.hidden = !visible;
      if (visible) matches += 1;
    }
    matchCount.textContent = matchCount.textContent.replace(/^\d+/, matches);
    for (const menu of menus) {
      const menuInputs = Array.from(menu.querySelectorAll("input"));
      const checked = menuInputs.filter(input => input.checked).length;
      menu.querySelector(".filter-selection").textContent = checked + "/" + menuInputs.length;
    }
  };
  filterBar.addEventListener("change", event => {
    if (event.target.matches("input[data-filter-key]")) applyFilters();
  });
  document.getElementById("reset-filters").addEventListener("click", () => {
    for (const input of inputs) input.checked = true;
    applyFilters();
  });
}
