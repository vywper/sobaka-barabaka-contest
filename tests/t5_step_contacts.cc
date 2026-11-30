#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo/physics/Contact.hh>
#include <gazebo/physics/ContactManager.hh>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <map>
#include <string>

namespace gazebo {
class PhysicsRecorder : public ModelPlugin {
    using Tick = std::int64_t;
    using Pair = std::pair<std::string, std::string>;
    static constexpr Tick millisecond = 1000000;
    physics::WorldPtr world;
    physics::ContactManager *manager = nullptr;
    event::ConnectionPtr update;
    std::ofstream log{"/tmp/t5-contacts.log"};
    std::map<Pair, Tick> first_frame;
    Tick previous = -1;
    int samples = 0;

    void step() {
        auto time = world->SimTime();
        const Tick now = static_cast<Tick>(time.sec) * 1000000000 + time.nsec;
        if (now == previous) return;
        if (previous >= 0 && now - previous != millisecond) {
            log << "gap " << previous * 1e-9 << " " << now * 1e-9 << std::endl;
            first_frame.clear();
        }
        previous = now;

        std::map<Pair, double> forces;
        const auto &contacts = manager->GetContacts();
        const auto count = manager->GetContactCount();
        for (unsigned i = 0; i < count; ++i) {
            const auto *contact = contacts[i];
            if (!contact || !contact->collision1 || !contact->collision2) continue;
            auto a = contact->collision1->GetScopedName();
            auto b = contact->collision2->GetScopedName();
            if (b.find("go1::") == 0) std::swap(a, b);
            if (a.find("go1::") != 0 || b.find("go1::") == 0) continue;
            if (a.find("foot") != std::string::npos &&
                (b.find("ground_plane::") == 0 || b.find("floor::") == 0)) continue;
            auto &force = forces[{a,b}];
            for (int k = 0; k < contact->count; ++k)
                force += contact->wrench[k].body1Force.Length();
        }
        std::map<Pair, Tick> current;
        for (const auto &item: forces) {
            if (item.second < 5.0) continue;
            auto found = first_frame.find(item.first);
            auto start = found == first_frame.end() ? now : found->second;
            if (start >= 0 && now - start >= 20 * millisecond) {
                log << "contact " << now * 1e-9 << " " << item.first.first << " "
                    << item.first.second << std::endl;
                start = -1;
            }
            current.emplace(item.first, start);
        }
        first_frame.swap(current);
        if (++samples % 1000 == 1)
            log << "sample " << samples << " " << now * 1e-9 << std::endl;
    }
public:
    void Load(physics::ModelPtr model, sdf::ElementPtr) override {
        world = model->GetWorld();
        manager = world->Physics()->GetContactManager();
        // читаем каждую итерацию ode напрямую, чтобы очередь транспорта не скрывала шаги
        manager->SetNeverDropContacts(true);
        log << std::setprecision(12);
        update = event::Events::ConnectWorldUpdateEnd([this](){ step(); });
    }
};
GZ_REGISTER_MODEL_PLUGIN(PhysicsRecorder)
}
