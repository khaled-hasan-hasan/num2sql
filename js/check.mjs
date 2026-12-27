// The JavaScript version on the command line, to compare it with the Python version.
//   node js/check.mjs report.md data.csv          every number of a report, as JSON
//   node js/check.mjs --gap 1,382,521 1,339,139 data.csv
import { readFileSync } from "node:fs";
import { basename } from "node:path";
import { Checker, Table, readCsv, setup } from "./num2sql.js";

const here = new URL(".", import.meta.url), bytes = readFileSync(new URL("words.bin", here));
setup(JSON.parse(readFileSync(new URL("tables.json", here), "utf8")), bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
const args = process.argv.slice(2), data = args.pop(), t0 = performance.now();
const c = new Checker(new Table(readCsv(readFileSync(data, "utf8")), basename(data))), t1 = performance.now();
const got = args[0] === "--gap" ? c.gap(args[1], args[2]).map((x) => ({ sql: x.sql, value: x.value, says: x.says }))
  : c.check(readFileSync(args[0], "utf8")).map((a) => ({ number: a.number.text, verdict: a.verdict, fits: a.fits, sql: a.best?.sql, value: a.best?.value, says: a.best?.says, plain: a.plain?.sql ?? null }));
console.log(JSON.stringify(got));
console.error(`${c.table.n} rows read in ${Math.round(t1 - t0)} ms, ${got.length} answers in ${Math.round(performance.now() - t1)} ms`);
