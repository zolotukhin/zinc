import type { APIRoute } from 'astro';
import data from '../../../data/inkling-rx9070xt-prefill.json';

export const GET: APIRoute = () =>
  new Response(JSON.stringify(data, null, 2), {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
