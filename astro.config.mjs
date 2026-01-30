// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import mermaid from 'astro-mermaid';

export default defineConfig({
  integrations: [
    // Mermaid MUST come before Starlight
    mermaid(),
    starlight({
      title: 'Deep Learning',
      description: 'A dual-reader learning companion for Deep Learning by Goodfellow, Bengio & Courville',
      customCss: ['./src/styles/custom.css'],
      sidebar: [
        { label: 'Book Overview', slug: 'overview' },
        {
          label: 'Part I: Applied Math and ML Basics',
          items: [
            { label: '1. Introduction', slug: 'chapters/01-introduction/overview' },
            { label: '2. Linear Algebra', slug: 'chapters/02-linear-algebra/overview' },
            { label: '3. Probability and Information Theory', slug: 'chapters/03-probability/overview' },
            { label: '4. Numerical Computation', slug: 'chapters/04-numerical-computation/overview' },
            { label: '5. Machine Learning Basics', slug: 'chapters/05-ml-basics/overview' },
          ],
        },
        {
          label: 'Part II: Deep Networks: Modern Practices',
          items: [
            { label: '6. Deep Feedforward Networks', slug: 'chapters/06-deep-feedforward/overview' },
            { label: '7. Regularization', slug: 'chapters/07-regularization/overview' },
            { label: '8. Optimization', slug: 'chapters/08-optimization/overview' },
            { label: '9. Convolutional Networks', slug: 'chapters/09-cnn/overview' },
            { label: '10. Sequence Modeling', slug: 'chapters/10-rnn/overview' },
            { label: '11. Practical Methodology', slug: 'chapters/11-practical-methodology/overview' },
            { label: '12. Applications', slug: 'chapters/12-applications/overview' },
          ],
        },
        {
          label: 'Part III: Deep Learning Research',
          items: [
            { label: '13. Linear Factor Models', slug: 'chapters/13-linear-factor-models/overview' },
            { label: '14. Autoencoders', slug: 'chapters/14-autoencoders/overview' },
            { label: '15. Representation Learning', slug: 'chapters/15-representation-learning/overview' },
            { label: '16. Structured Probabilistic Models', slug: 'chapters/16-structured-models/overview' },
            { label: '17. Monte Carlo Methods', slug: 'chapters/17-monte-carlo/overview' },
            { label: '18. Partition Function', slug: 'chapters/18-partition-function/overview' },
            { label: '19. Approximate Inference', slug: 'chapters/19-approximate-inference/overview' },
            { label: '20. Deep Generative Models', slug: 'chapters/20-deep-generative/overview' },
          ],
        },
        {
          label: 'Core Concepts',
          autogenerate: { directory: 'concepts' },
        },
        {
          label: 'Learning Paths',
          autogenerate: { directory: 'paths' },
        },
      ],
    }),
  ],
});
