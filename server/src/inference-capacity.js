/** Physical execution capacity; the feedback controller chooses how much to use.
 * @param {number} cpus
 */
function cpuCapacity(cpus) {
  const threads = Math.min(4, Math.max(1, Math.floor(cpus / 2)));
  const slots = Math.max(1, Math.floor(cpus / threads));
  return { cpus, threads, slots, poolSize: Math.max(4, slots + 1) };
}

module.exports = { cpuCapacity };
