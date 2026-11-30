#include <gazebo/gazebo_client.hh>
#include <gazebo/msgs/msgs.hh>
#include <gazebo/transport/transport.hh>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>

using Pair = std::pair<std::string, std::string>;
using Tick = std::int64_t;
constexpr Tick millisecond = 1000000;
std::map<Tick, std::set<Pair>> pending;
std::map<Pair, Tick> since;
std::mutex callback_mutex;
Tick previous = -1;
unsigned samples = 0;

double seconds(Tick t) { return static_cast<double>(t) * 1e-9; }

void check_step(Tick t, const std::set<Pair>& pairs) {
  // после настоящего пропуска нельзя подтвердить непрерывность нагрузки
  if (previous >= 0 && t - previous != millisecond) {
    std::cout << "gap " << seconds(previous) << " " << seconds(t) << std::endl;
    since.clear();
  }
  previous = t;
  std::map<Pair, Tick> next;
  for (const auto &p : pairs) {
    auto found = since.find(p);
    Tick start = found == since.end() ? t : found->second;
    if (start >= 0 && t - start >= 20 * millisecond) {
      std::cout << "contact " << seconds(t) << " " << p.first << " " << p.second << std::endl;
      start = -1;
    }
    next.emplace(p, start);
  }
  since.swap(next);
  if (++samples % 1000 == 1)
    std::cout << "sample " << samples << " " << seconds(t) << std::endl;
}

void observe(ConstContactsPtr &msg) {
  std::lock_guard<std::mutex> lock(callback_mutex);
  Tick t = static_cast<Tick>(msg->time().sec()) * 1000000000 + msg->time().nsec();
  if (t <= previous) return;
  auto &pairs = pending[t];
  std::map<Pair, double> force;
  for (const auto &contact : msg->contact()) {
    auto a = contact.collision1(), b = contact.collision2();
    if (b.find("go1::") == 0) std::swap(a, b);
    if (a.find("go1::") != 0 || b.find("go1::") == 0) continue;
    if (a.find("foot") != std::string::npos &&
        (b.find("ground_plane::") == 0 || b.find("floor::") == 0)) continue;
    double &total = force[{a, b}];
    for (const auto &wrench : contact.wrench()) {
      const auto &f = wrench.body_1_wrench().force();
      total += std::hypot(f.x(), f.y(), f.z());
    }
  }
  for (const auto &item : force)
    if (item.second >= 5.0) pairs.insert(item.first);
  // транспорт gazebo иногда доставляет соседние физические шаги в обратном порядке
  const Tick watermark = pending.rbegin()->first - 250 * millisecond;
  while (!pending.empty() && pending.begin()->first <= watermark) {
    auto first = pending.begin();
    check_step(first->first, first->second);
    pending.erase(first);
  }
}

int main(int argc, char **argv) {
  std::cout << std::setprecision(12);
  gazebo::client::setup(argc, argv);
  gazebo::transport::NodePtr node(new gazebo::transport::Node());
  node->Init(argc > 1 ? argv[1] : "course_w10");
  auto sub = node->Subscribe("~/physics/contacts", observe);
  while (!gazebo::transport::is_stopped())
    std::this_thread::sleep_for(std::chrono::seconds(1));
  gazebo::client::shutdown();
}
