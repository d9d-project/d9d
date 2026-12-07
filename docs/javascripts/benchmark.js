// Renders the ```benchmark fences of the docs as interactive ECharts charts.
//
// A fence holds JSON: {"data": "<kernel>/<device>.json", "mode": "forward", "config": {"hidden_size": 4096}}.
// The data path is relative to docs/kernel/benchmark/, where d9d_kernel_dev.benchmark saves the results.
// With "metric": "memory", the chart shows the extra memory of a call instead of the metric of the benchmark. With
// "metric": "error" and "error": "<name>", it shows the named error of a call against the reference.

const ECHARTS_URL = "https://cdn.jsdelivr.net/npm/echarts@5.6.0/dist/echarts.min.js";

// The implementation of d9d, e.g. "d9d" or "d9d, grad_threshold=2^-5", gets the accent color of the theme. The others
// get colors that read on both schemes.
const D9D_PROVIDER = /^d9d(,|$)/;
const PROVIDER_COLORS = ["#f59e0b", "#10b981", "#ef4444", "#3b82f6", "#ec4899", "#14b8a6", "#8b5cf6"];

const MODE_NAMES = { forward: "forward pass", backward: "backward pass", forward_backward: "forward and backward pass" };

function chartMetric(results, spec) {
  switch (spec.metric) {
    case undefined:
      return {
        value: (point) => point.value,
        name: results.metric.name.toLowerCase(),
        unit: results.metric.unit,
        better: "higher",
        axis: "value",
      };
    case "memory":
      // The memory of the implementations spans orders of magnitude, so it gets a log axis like the errors.
      return { value: (point) => point.extra_mib, name: "extra memory", unit: "MiB", better: "lower", axis: "log" };
    case "error":
      if (spec.error === undefined) {
        throw new Error('"metric": "error" needs "error": "<name>"');
      }
      return { value: (point) => point.errors?.[spec.error], name: `${spec.error} error`, unit: "", better: "lower", axis: "log" };
    default:
      throw new Error(`unknown metric (${spec.metric})`);
  }
}

let echartsPromise = null;
const dataPromises = new Map();
const charts = new Set();
const observers = new Set();

function loadEcharts() {
  if (window.echarts) {
    return Promise.resolve(window.echarts);
  }
  if (echartsPromise === null) {
    echartsPromise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = ECHARTS_URL;
      script.onload = () => resolve(window.echarts);
      script.onerror = reject;
      document.head.appendChild(script);
    });
  }
  return echartsPromise;
}

function loadData(path) {
  if (!dataPromises.has(path)) {
    // __md_scope is the root of the site on every page, so the path works with instant navigation.
    const url = new URL(`kernel/benchmark/${path}`, __md_scope);
    dataPromises.set(path, fetch(url).then((response) => response.json()));
  }
  return dataPromises.get(path);
}

function themeColors() {
  const style = getComputedStyle(document.body);
  const variable = (name) => style.getPropertyValue(name).trim();
  return {
    text: variable("--md-default-fg-color"),
    textLight: variable("--md-default-fg-color--light"),
    grid: variable("--md-default-fg-color--lightest"),
    background: variable("--md-default-bg-color"),
    accent: variable("--md-accent-fg-color"),
    font: variable("--md-text-font-family"),
  };
}

function sameConfig(left, right) {
  const keys = Object.keys(right);
  return Object.keys(left).length === keys.length && keys.every((key) => left[key] === right[key]);
}

function formatCount(value) {
  return value >= 1024 && value % 1024 === 0 ? `${value / 1024}K` : `${value}`;
}

function chartOption(results, spec, colors) {
  const series = results.series.filter(
    (entry) => entry.mode === spec.mode && sameConfig(entry.config, spec.config),
  );
  const xValues = [...new Set(series.flatMap((entry) => entry.points.map((point) => point.x)))].sort(
    (left, right) => left - right,
  );
  const metric = chartMetric(results, spec);
  const unit = metric.unit;
  let paletteIndex = 0;
  return {
    backgroundColor: "transparent",
    textStyle: { fontFamily: colors.font, color: colors.text },
    // Charts draw when their tab opens, so an animation would look like a flicker.
    animation: false,
    title: {
      // A page can show several kernels, so the title names the kernel of the chart.
      text: `${results.kernel}, ${MODE_NAMES[spec.mode] ?? spec.mode}: ${[metric.name, metric.unit].filter(Boolean).join(", ")}, ${metric.better} is better`,
      subtext: [results.device, results.dtype, ...Object.entries(spec.config).map(([key, value]) => `${key} ${value}`)].join(", "),
      left: 0,
      textStyle: { fontSize: 13, fontWeight: 500, color: colors.text },
      subtextStyle: { fontSize: 11, color: colors.textLight },
    },
    // Many implementations wrap the legend into a second row, so the unit goes into the title instead of the axis.
    legend: { top: 44, left: 0, right: 32, textStyle: { color: colors.text }, inactiveColor: colors.grid },
    grid: { top: 96, left: 8, right: 16, bottom: 32, containLabel: true },
    tooltip: {
      trigger: "axis",
      backgroundColor: colors.background,
      borderColor: colors.grid,
      textStyle: { color: colors.text, fontFamily: colors.font },
      valueFormatter: (value) => {
        if (value === undefined) {
          return "-";
        }
        return unit === "" ? value.toExponential(1) : `${value.toFixed(1)} ${unit}`;
      },
    },
    toolbox: {
      right: 0,
      feature: { saveAsImage: { title: "Save", backgroundColor: colors.background } },
      iconStyle: { borderColor: colors.textLight },
    },
    xAxis: {
      type: "category",
      name: results.x_name,
      nameLocation: "middle",
      nameGap: 28,
      data: xValues.map(formatCount),
      axisLine: { lineStyle: { color: colors.grid } },
      axisLabel: { color: colors.textLight },
    },
    yAxis: {
      type: metric.axis,
      axisLabel: { color: colors.textLight },
      splitLine: { lineStyle: { color: colors.grid, type: "dashed" } },
    },
    series: series.map((entry) => {
      const isD9d = D9D_PROVIDER.test(entry.provider);
      const color = isD9d ? colors.accent : PROVIDER_COLORS[paletteIndex++ % PROVIDER_COLORS.length];
      const byX = new Map(entry.points.map((point) => [point.x, metric.value(point)]));
      return {
        name: entry.provider,
        type: "line",
        data: xValues.map((x) => byX.get(x)),
        color,
        symbol: "circle",
        symbolSize: isD9d ? 7 : 5,
        lineStyle: { width: isD9d ? 3 : 2 },
        z: isD9d ? 3 : 2,
        emphasis: { focus: "series" },
      };
    }),
  };
}

async function drawChart(container) {
  const [echarts, results] = await Promise.all([loadEcharts(), loadData(container.benchmarkSpec.data)]);
  const option = chartOption(results, container.benchmarkSpec, themeColors());
  let chart = echarts.getInstanceByDom(container);
  if (!chart) {
    chart = echarts.init(container, null, { renderer: "svg" });
    charts.add(chart);
  }
  chart.setOption(option, { notMerge: true });
}

function showError(container, error) {
  container.textContent = `Cannot render the benchmark: ${error}`;
}

function renderPage() {
  for (const fence of document.querySelectorAll("pre.d9d-benchmark")) {
    const container = document.createElement("div");
    container.className = "d9d-benchmark-chart";
    container.style.height = "420px";
    container.benchmarkSpec = JSON.parse(fence.textContent);
    fence.replaceWith(container);
    const observer = new ResizeObserver(([entry]) => {
      // A chart in a hidden tab has no width. It draws when its tab opens, and it keeps its layout when the tab
      // closes, so it does not redraw from zero size on the next open.
      if (entry.contentRect.width === 0) {
        return;
      }
      const chart = window.echarts?.getInstanceByDom(container);
      if (chart) {
        chart.resize();
      } else {
        drawChart(container).catch((error) => showError(container, error));
      }
    });
    observer.observe(container);
    observers.add(observer);
  }
}

// Instant navigation swaps the page without a reload, so the charts render on every page change.
document$.subscribe(() => {
  for (const observer of observers) {
    observer.disconnect();
  }
  observers.clear();
  for (const chart of charts) {
    chart.dispose();
  }
  charts.clear();
  renderPage();
});

// The colors come from the theme, so the drawn charts update when the reader switches the color scheme.
new MutationObserver(() => {
  for (const chart of charts) {
    drawChart(chart.getDom()).catch((error) => showError(chart.getDom(), error));
  }
}).observe(document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
