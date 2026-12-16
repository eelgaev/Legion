// Shows every <time datetime="..."> in the reader's own time zone ("2026-12-16 11:23 GMT+2").
// The page text is the UTC time, so without JavaScript the date and time are still right.
for (const t of document.querySelectorAll("time[datetime]")) {
  const d = new Date(t.dateTime);
  if (isNaN(d)) continue;
  const p = (n) => String(n).padStart(2, "0");
  const zone = new Intl.DateTimeFormat(undefined, { timeZoneName: "short" })
    .formatToParts(d).find((x) => x.type === "timeZoneName")?.value ?? "";
  t.textContent = `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ` +
    `${p(d.getHours())}:${p(d.getMinutes())} ${zone}`.trimEnd();
  t.title = d.toISOString().replace(".000Z", "Z");
}
