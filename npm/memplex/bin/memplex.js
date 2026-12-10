#!/usr/bin/env node

const { spawnSync } = require("node:child_process");
const path = require("node:path");
const { version } = require("../package.json");

const installerPath = path.join(__dirname, "..", "install-agent.sh");

function printHelp() {
  console.log(`Memplex agent memory

Usage:
  npx memplex setup [options]
  npx memplex install [options]
  npx memplex uninstall [options]
  npx memplex [--output json] <command> [arguments]
  npx memplex --version

Common options:
  --agent <name>          auto, codex, claude-code, openclaw, hermes, antigravity, or all
  --project-path <path>   Project path for memory isolation
  --user-id <id>          User id for memory namespace
  --dry-run               Show planned commands/files

Examples:
  npx memplex setup
  npx memplex setup --agent codex --project-path "$PWD"
  npx memplex --output json doctor --agent codex --smoke
  npx memplex recall "Which storage did we choose?"
  npx memplex uninstall --agent all

Memory commands use the Python environment created by setup. If you installed
with --venv-dir, set MEMPLEX_VENV_DIR to the same directory.
`);
}

function runInstaller(args) {
  if (args.some((arg) => arg === "--package" || arg.startsWith("--package="))) {
    console.error("package override is not allowed");
    process.exit(2);
  }
  const installerArgs = [installerPath].concat(args);
  const result = spawnSync("bash", installerArgs, {
    stdio: "inherit",
    env: process.env,
  });
  process.exit(result.status === null ? 1 : result.status);
}

function runMemoryCommand(args) {
  const dataHome = process.env.XDG_DATA_HOME ||
    path.join(process.env.HOME || process.cwd(), ".local", "share");
  const venv = process.env.MEMPLEX_VENV_DIR || path.join(dataHome, "memplex", "agent-venv");
  const python = path.resolve(venv, "bin", "python");
  const dispatch = `from importlib.metadata import PackageNotFoundError, version
import sys

expected = sys.argv[1]
try:
    installed = version("memplex")
except PackageNotFoundError:
    installed = "missing"
if installed != expected:
    sys.exit(f"Managed Memplex version is {installed}. Run npx memplex@{expected} setup.")
from memplex.adapters.cli import main
sys.exit(main(sys.argv[2:]))
`;
  const result = spawnSync(python, ["-I", "-c", dispatch, version, ...args], {
    stdio: "inherit",
  });
  if (result.error) {
    console.error(`Cannot run ${python}: ${result.error.message}. Run npx memplex@${version} setup.`);
  }
  process.exit(result.status ?? 1);
}

const argv = process.argv.slice(2);
const command = argv[0];

if (!command || command === "-h" || command === "--help" || command === "help") {
  printHelp();
  process.exit(0);
}

if (command === "--version") {
  console.log(`memplex ${version}`);
  process.exit(0);
}

const cliOptions = ["--config", "--output", "--verbose"];
if (command.startsWith("-") && !cliOptions.includes(command.split("=")[0])) {
  runInstaller(argv);
}

if (["setup", "install", "stepup"].includes(command)) {
  runInstaller(argv.slice(1));
}

if (["uninstall", "remove"].includes(command)) {
  runInstaller(argv.slice(1).concat("--uninstall"));
}

if (command === "agent" && ["install", "setup"].includes(argv[1])) {
  runInstaller(argv.slice(2));
}

if (command === "agent" && ["uninstall", "remove"].includes(argv[1])) {
  runInstaller(argv.slice(2).concat("--uninstall"));
}

runMemoryCommand(argv);
