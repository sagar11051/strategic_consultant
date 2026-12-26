import { useState, type FormEvent } from "react";
import { api, useAct } from "../api";
import { Button, Field, Problem } from "../ui";

export function Login({ demo }: { demo: boolean }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const signIn = useAct(() => api("/login", "POST", { email, password }));
  const enterDemo = useAct(() => api("/demo-login", "POST"));

  function submit(event: FormEvent) {
    event.preventDefault();
    signIn.mutate();
  }

  return (
    <main className="login">
      <section className="login-intro">
        <h1>Orders, clients, and research in one place, with a person at every decision.</h1>
        <p>It reads what arrives, prepares the work, and stops where someone should look.</p>
        <figure className="held" aria-label="Example of an order held for a person">
          <p>
            “Container: <mark>KQLU6011678</mark>”
          </p>
          <p>Check digit is 8 but should be 3. Likely a typo.</p>
        </figure>
      </section>
      <section className="login-form">
        {demo ? (
          <>
            <h2>Demo workspace</h2>
            <p>A freight forwarder with invented clients and orders. The AI replies are scripted, and nothing leaves this computer.</p>
            <Button variant="main" busy={enterDemo.isPending} onClick={() => enterDemo.mutate()}>
              Open the demo
            </Button>
            <Problem error={enterDemo.error} />
          </>
        ) : (
          <form onSubmit={submit}>
            <h2>Sign in</h2>
            <Field label="Email">
              {(id) => <input id={id} type="email" autoComplete="username" required value={email} onChange={(e) => setEmail(e.target.value)} />}
            </Field>
            <Field label="Password">
              {(id) => (
                <input id={id} type="password" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} />
              )}
            </Field>
            <Problem error={signIn.error} />
            <Button variant="main" type="submit" busy={signIn.isPending}>
              Sign in
            </Button>
          </form>
        )}
      </section>
    </main>
  );
}
