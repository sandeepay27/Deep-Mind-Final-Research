import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'

export function About() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">About and Methodology</h1>
        <p className="mt-1 text-sm text-[var(--text-muted)]">
          A multimodal fake social media account detector combining four independent models.
        </p>
      </div>

      <Card>
        <CardHeader><CardTitle>Modules</CardTitle></CardHeader>
        <CardContent className="space-y-3 text-sm leading-relaxed">
          <p><strong>Module 1: Metadata.</strong> Stacking (XGBoost, LightGBM and CatBoost) into a Logistic
            Regression over followers, following, age and activity, tuned with Optuna. Trained on real
            plus simulated data, evaluated on a frozen real holdout. AUC 0.97.</p>
          <p><strong>Module 2: Text and Language.</strong> Soft voting ensemble (LightGBM, CatBoost and
            XGBoost) over username and bio lexical features plus TF IDF and SVD on real bio text. AUC 0.95.</p>
          <p><strong>Module 3: Layout and Asset Consistency.</strong> Hybrid SVM, XGBoost and Random Forest
            soft vote over profile completeness flags. Trained on real data only, since simulated layout
            data did not transfer. AUC 0.83.</p>
          <p><strong>Module 4: Behaviour.</strong> Comparative model selection (Logistic Regression, SVM,
            Random Forest and XGBoost) into a Logistic Regression, plus a feature importance weighted
            Behavioural Suspicion Score. Trained and evaluated on simulated data, since no public per
            account multimodal real dataset exists; its real world signal comes from pasted comments.</p>
          <p><strong>Comment Spam.</strong> TF IDF plus Logistic Regression trained on real YouTube comment
            data (AUC 0.99). When comments are supplied, the account level spam ratio feeds Module 4 spam
            comment rate directly from real text instead of a simulated placeholder.</p>
        </CardContent>
      </Card>

      <Card>
        <CardHeader><CardTitle>Fusion</CardTitle></CardHeader>
        <CardContent className="space-y-2 text-sm leading-relaxed">
          <p>
            The default score is a <strong>transparent weighted average</strong> across whatever modules
            have sufficient input, renormalised over the available subset. This is not the raw GBM meta
            learner, because a live profile routinely lacks Module 4 behavioural inputs.
          </p>
          <p>
            Default weights: Metadata 0.35, Text 0.30, Layout 0.20 and Behaviour 0.15, roughly
            proportional to each module real holdout AUC. Weights are adjustable on the analysis result.
          </p>
          <p>
            An experimental GBM fusion mode is available when all four modules are populated. On simulated
            data the modules already saturate (about 0.99 to 1.0 AUC), so the GBM score is
            indistinguishable from simple averaging. This validates that the fusion mechanism works, not
            that the meta learner beats averaging on real data.
          </p>
        </CardContent>
      </Card>

      <Card>
        <CardHeader><CardTitle>Honesty notes</CardTitle></CardHeader>
        <CardContent className="space-y-2 text-sm leading-relaxed">
          <p>Real held out numbers: <strong>Metadata 0.97, Text 0.95 and Layout 0.83 AUC</strong>, plus a
            real data comment spam model at <strong>0.99 AUC</strong>. Module 4 and fusion are validated on
            simulated data only.</p>
          <p>Key finding: models trained only on simulated data and evaluated on real accounts drop to near
            chance, which is why Modules 1 to 3 are trained and evaluated primarily on real data rather
            than simulated proxies. See the Results and Metrics page for the transfer chart.</p>
        </CardContent>
      </Card>

      <Card>
        <CardHeader><CardTitle>Live collection and disclaimer</CardTitle></CardHeader>
        <CardContent className="space-y-2 text-sm leading-relaxed">
          <p>Live mode uses a Playwright browser to visit a public profile, capturing a screenshot at each
            step and extracting best effort public fields. This is for research and demonstration only, on
            public profiles only, and automated access may violate a platform's Terms of Service. Scrape
            failures degrade gracefully to manual entry rather than crashing the analysis.</p>
        </CardContent>
      </Card>
    </div>
  )
}
