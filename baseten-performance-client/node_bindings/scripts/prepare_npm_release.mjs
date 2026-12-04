import fs from "node:fs"
import path from "node:path"
import process from "node:process"

const workspace = process.cwd()
const rootPackagePath = path.join(workspace, "package.json")
const npmDirectory = path.join(workspace, "npm")
const rootPackage = JSON.parse(fs.readFileSync(rootPackagePath, "utf8"))

const platformPackages = fs
  .readdirSync(npmDirectory, { withFileTypes: true })
  .filter((entry) => entry.isDirectory())
  .map((entry) => {
    const directory = path.join(npmDirectory, entry.name)
    const packagePath = path.join(directory, "package.json")
    const packageJson = JSON.parse(fs.readFileSync(packagePath, "utf8"))
    const binaryPath = path.join(directory, packageJson.main)
    return { binaryPath, packagePath, packageJson }
  })

// Releases can contain a subset of the configured targets. Use the downloaded
// artifacts as the source of truth even if npm/ contains an older local build.
let preparedPackages
if (process.argv.includes("--collect-artifacts")) {
  const artifacts = new Map()
  const directory = path.join(workspace, "artifacts")
  for (const file of fs.readdirSync(directory, { recursive: true })) {
    if (!file.endsWith(".node")) continue
    const name = path.basename(file)
    if (artifacts.has(name)) throw new Error(`Duplicate artifact ${name}`)
    artifacts.set(name, path.join(directory, file))
  }
  preparedPackages = platformPackages.filter(({ binaryPath, packageJson }) => {
    if (artifacts.has(packageJson.main)) return true
    if (fs.existsSync(binaryPath)) throw new Error(`Stale platform binary ${binaryPath}`)
    return false
  })
  if (preparedPackages.length !== artifacts.size) {
    throw new Error("A downloaded native binary has no matching platform package")
  }
  for (const { binaryPath, packageJson } of preparedPackages) {
    fs.copyFileSync(artifacts.get(packageJson.main), binaryPath)
  }
} else {
  preparedPackages = platformPackages.filter(({ binaryPath }) => fs.existsSync(binaryPath))
}
const skippedPackages = platformPackages.filter(
  (pkg) => !preparedPackages.includes(pkg)
)

if (preparedPackages.length === 0) {
  throw new Error("No platform packages contain native binaries")
}

for (const { binaryPath, packageJson } of preparedPackages) {
  if (!packageJson.name || !packageJson.main) {
    throw new Error(`Invalid platform package for ${binaryPath}`)
  }
  if (packageJson.version !== rootPackage.version) {
    throw new Error(
      `${packageJson.name} has version ${packageJson.version}; expected ${rootPackage.version}`
    )
  }
  if (fs.statSync(binaryPath).size === 0) {
    throw new Error(`${binaryPath} is empty`)
  }
}

const optionalDependencies = Object.fromEntries(
  preparedPackages
    .map(({ packageJson }) => [packageJson.name, packageJson.version])
    .sort(([left], [right]) => left.localeCompare(right))
)

if (Object.keys(optionalDependencies).length !== preparedPackages.length) {
  throw new Error("Platform package names must be unique")
}

if (!rootPackage.repository?.url) {
  throw new Error("Root package is missing the repository URL required for npm provenance")
}

for (const { packagePath, packageJson } of preparedPackages) {
  packageJson.repository = rootPackage.repository
  fs.writeFileSync(packagePath, `${JSON.stringify(packageJson, null, 2)}\n`)
}

rootPackage.optionalDependencies = optionalDependencies
fs.writeFileSync(rootPackagePath, `${JSON.stringify(rootPackage, null, 2)}\n`)

for (const { packageJson } of skippedPackages) {
  console.log(`Skipping ${packageJson.name}: native binary was not built`)
}
console.log(
  `Prepared ${preparedPackages.length} platform packages for ${rootPackage.name}@${rootPackage.version}`
)
